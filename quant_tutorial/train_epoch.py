"""One bounded assistant-only LoRA SFT epoch; online SwanLab is a prerequisite."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
from shutil import which
import subprocess
import time

import numpy as np
import pytrio as trio
import swanlab
from transformers import AutoTokenizer

from .base_rollout import MODEL
from .semantic_exam import combination_scores, panels

BATCH = 16
RANK = 16
SEED = 17
LR = 1e-4
TRAIN_HASH = '6b5beed6022e1fb60bf51ee9bc2e51b4e6c5788d4a9574ebdbcfc4bd14d3ec94'
INPUT_LIMIT = 64407
SUPERVISED = 4224


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_file(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def append(path, obj):
    with path.open('a') as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def encode_prompt(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


def prepare(tok, train, manifest):
    if sha(train) != TRAIN_HASH or manifest['files']['train/messages.jsonl']['sha256'] != TRAIN_HASH:
        raise ValueError('training file differs from frozen corpus')
    batch_rows = []
    for line in train.read_text().splitlines():
        row = json.loads(line)
        messages = row['messages']
        if [m['role'] for m in messages] != ['system', 'user', 'assistant']:
            raise ValueError('training schema mismatch')
        prompt = encode_prompt(tok, messages[:-1]); answer = messages[-1]['content']
        target = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
        if tok.decode(target[:-1], clean_up_tokenization_spaces=False) != answer:
            raise ValueError('completion tokenization mismatch')
        ids = prompt + target
        w = np.zeros(len(ids) - 1, dtype=np.float32); w[len(prompt)-1:] = 1
        datum = trio.Datum(model_input=trio.ModelInput.from_ints(ids[:-1]), loss_fn_inputs={
            'target_tokens': np.asarray(ids[1:], dtype=np.int32), 'weights': w})
        batch_rows.append((row['id'], datum, len(prompt)-1, len(target)))
    if (len(batch_rows) != 288 or len({r[0] for r in batch_rows}) != 288 or
            sum(r[2]+r[3] for r in batch_rows) != INPUT_LIMIT or sum(r[3] for r in batch_rows) != SUPERVISED):
        raise ValueError('epoch exceeds or differs from the authorized token/row plan')
    return batch_rows


def evaluate(client, tok, baseline, out, model_path):
    """Use identical archived base prompts; no extra paid base evaluation or blind access."""
    sampler = client.create_sampling_client(base_model=MODEL, model_path=model_path)
    cfg = json.loads((baseline/'config.json').read_text()); base = json.loads((baseline/'report.json').read_text())
    rows = [json.loads(l) for l in (baseline/'answers.jsonl').read_text().splitlines()]
    if (len(rows)!=16 or [r['key'] for r in rows]!=list(cfg['questions']) or cfg['model']!=MODEL or
            cfg['sampling'] != {'seed':17, 'temperature':0.4,'max_tokens':384,'stop':[tok.eos_token_id]}):
        raise ValueError('development budget or baseline changed')
    scores = {}; inputs = outputs = 0; panel = panels()
    for row in rows:
        k = row['key']; ids = row['prompt_ids']
        if encode_prompt(tok,[{'role':'system','content':cfg['system']},{'role':'user','content':cfg['questions'][k]}]) != ids:
            raise ValueError('development prompt token mismatch')
        response = sampler.sample(trio.ModelInput.from_ints(ids), num_samples=1, sampling_params=trio.SamplingParams(**cfg['sampling'])).result()
        seq=response.sequences[0]; tokens=list(seq.tokens)
        if response.input_tokens!=len(ids) or len(tokens)!=len(seq.logprobs): raise ValueError('sampling alignment')
        raw=tok.decode(tokens[:-1] if tokens[-1:]==[tok.eos_token_id] else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        scores[k] = combination_scores(k,raw,panel); inputs+=len(ids); outputs+=len(tokens)
        append(out/'dev_answers.jsonl',dict(key=k, raw=raw, tokens=tokens, logprobs=list(seq.logprobs), input_tokens=len(ids)))
    def totals(report): return {k:sum(r[k]=='correct_values' for r in report.values()) for k in ('strict','body')}
    return dict(items=16, base=totals(base), lora=totals(scores), scores=scores, input_tokens=inputs, sampled_tokens=outputs)


def run(args):
    tok=AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    baseline=Path('examples/alpha-period-binding-dev-1-base'); base_cfg=json.loads((baseline/'config.json').read_text())
    tokenizer_hashes={p.name:sha(p) for p in args.tokenizer.iterdir() if p.is_file()}
    if tokenizer_hashes != base_cfg['tokenizer']: raise ValueError('wrong tokenizer')
    manifest=json.loads(args.manifest.read_text()); rows=prepare(tok,args.train,manifest)
    # A distributed snapshot need not be a Git checkout; the source hash is authoritative.
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True) if which('git') else None
    config=dict(model=MODEL, dataset=manifest['dataset'], train_sha256=TRAIN_HASH, manifest_sha256=sha(args.manifest),
                epochs=1,batch=BATCH,steps=len(rows)//BATCH,seed=SEED,rank=RANK,learning_rate=LR,
                train_mlp=True,train_attn=True,train_unembed=False,clip=1.0,adam=dict(beta1=0.9,beta2=0.95,eps=1e-8,weight_decay=0),
                loss='cross_entropy: assistant JSON and EOS only', order='frozen shuffled file order',input_tokens=INPUT_LIMIT,
                supervised_tokens=SUPERVISED, tokenizer=tokenizer_hashes, development=base_cfg['exam'],
                dev_config_sha256=sha(baseline/'config.json'), dev_base_sha256=sha(baseline/'answers.jsonl'),
                code_sha256=sha(Path(__file__)), git_head=revision.stdout.strip() if revision and revision.returncode == 0 else None,
                evaluation='last step only; no blind access', python=platform.python_version(),
                versions={k:version(k) for k in ('numpy','transformers','pytrio','swanlab')})
    if not args.execute:
        print(json.dumps(config,indent=2)); return
    out=args.output; out.mkdir(parents=True,exist_ok=False)
    config['started_utc']=datetime.now(timezone.utc).isoformat(); json_file(out/'config.json',config)
    service=trio.ServiceClient(api_key=os.environ['PYTRIO_API_KEY'])
    project=os.environ['SWANLAB_PROJ_NAME']; api=swanlab.Api(api_key=os.environ['SWANLAB_API_KEY'])
    sw=swanlab.init(project=project,name=out.name,mode='online',on_online_error='raise',public=False,
                    log_dir=str(Path('work/swanlab').resolve()),config=config,
                    settings={'terminal':{'proxy_type':'none'},'probe':{'hardware':False,'runtime':False,'git':False,
                              'requirements':False,'monitor':False,'swanlab':False}})
    completed=0
    try:
        path=sw.path.strip('/'); cloud=api.run(path)
        if cloud.name!=out.name: raise RuntimeError('cloud experiment identity mismatch')
        json_file(out/'swanlab.json',dict(path=path,url=sw.url,id=sw.id,project=project))
        sw.log({'run/preflight':1},step=0)
        # Require the cloud to return the metric before creating a training client.
        for _ in range(30):
            try:
                points = [point for series in api.run(path).metrics(['run/preflight'])['list'] for point in series.get('metrics', [])]
                if any(p.get('data') == 1 and p.get('index') == 0 for p in points): break
            except (KeyError,ValueError,TypeError): pass
            time.sleep(2)
        else: raise RuntimeError('preflight metric not visible on SwanLab')
        trainer=service.create_lora_training_client(base_model=MODEL,rank=RANK,seed=SEED,train_mlp=True,train_attn=True,train_unembed=False)
        adam=trio.AdamParams(learning_rate=LR,grad_clip_norm=1.0,**config['adam'])
        for start in range(0,len(rows),BATCH):
            group=rows[start:start+BATCH]; step=start//BATCH+1; t0=time.monotonic()
            append(out/'events.jsonl',dict(step=step,event='forward_start',sample_ids=[r[0] for r in group]))
            fw=trainer.forward_backward([r[1] for r in group],loss_fn='cross_entropy',auto_shift=False).result()
            n=sum(r[3] for r in group); loss=0.
            if len(fw.loss_fn_outputs)!=len(group): raise ValueError('forward output cardinality')
            for result,(_,datum,offset,length) in zip(fw.loss_fn_outputs,group):
                lp=np.asarray(result['logprobs'].tolist());
                if lp.shape!=(offset+length,): raise ValueError('logprob shape mismatch')
                loss-=lp[offset:].sum()
            loss=float(loss/n)
            if not math.isfinite(loss): raise RuntimeError('nonfinite supervised loss')
            append(out/'events.jsonl',dict(step=step,event='optimizer_requested'))
            op=trainer.optim_step(adam).result(); completed=step
            stats={'train/loss':loss,'train/supervised_tokens':n,'train/input_tokens':sum(r[2]+r[3] for r in group),
                   'train/update':step,'time/step_seconds':time.monotonic()-t0}
            for prefix,result in [('forward',fw),('optimizer',op)]:
                for k,v in (getattr(result,'metrics',None) or {}).items():
                    if isinstance(v,(int,float)) and math.isfinite(v): stats[f'{prefix}/{k}']=v
            append(out/'steps.jsonl',dict(step=step,metrics=stats)); sw.log(stats,step=step); print(f'step={step}/18 loss={loss:.5f}',flush=True)
        label=f'alpha-intent-{sw.id}-s18'; weights=trainer.save_weights_for_sampler(name=label).result().path
        cp={'step':completed,'sampler':weights};json_file(out/'checkpoint.json',cp); sw.config.update({'sampler_checkpoint':weights})
        cp['state']=trainer.save_state(name=label+'-state').result().path; json_file(out/'checkpoint.json',cp);sw.config.update({'state_checkpoint':cp['state']})
        report=evaluate(service,tok,baseline,out,weights); json_file(out/'dev_report.json',report)
        metrics={f'dev/{model}_{k}':v/report['items'] for model in ('base','lora') for k,v in report[model].items()}
        sw.log({**metrics,'dev/input_tokens':report['input_tokens'],'dev/sampled_tokens':report['sampled_tokens']},step=completed)
    except BaseException as exc:
        json_file(out/'failure.json',dict(type=type(exc).__name__,confirmed_updates=completed))
        sw.finish(state='crashed',error=type(exc).__name__); raise
    sw.finish()
    print(f'completed={completed}, SwanLab={sw.url}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,default=Path('corpora/alpha-intent-v1/train/messages.jsonl'))
    p.add_argument('--manifest',type=Path,default=Path('corpora/alpha-intent-v1/manifest.json'))
    p.add_argument('--tokenizer',type=Path,default=Path('work/qwen38-27b-tokenizer'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true',help='create an online experiment and incur training and development sampling costs')
    run(p.parse_args())
