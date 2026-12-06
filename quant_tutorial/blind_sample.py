"""Sample both frozen arms. Reads only blind questions, not targets or evaluator code."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path

import pytrio as trio
from transformers import AutoTokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--training-run', required=True, type=Path, help='directory with your config.json and step-18 checkpoint.json')
    args = ap.parse_args()
    root = Path('corpora/alpha-intent-v1'); run = args.training_run
    source = root/'blind/questions.jsonl'; tokenizer = Path('work/qwen38-27b-tokenizer')
    config = json.loads((run/'config.json').read_text()); cp = json.loads((run/'checkpoint.json').read_text())
    manifest = json.loads((root/'manifest.json').read_text()); model = manifest['model']
    if (sha(root/'manifest.json') != config['manifest_sha256'] or cp['step'] != 18 or model != config['model']
            or sha(source) != manifest['files']['blind/questions.jsonl']['sha256']
            or {p.name:sha(p) for p in tokenizer.iterdir() if p.is_file()} != config['tokenizer']):
        raise ValueError('frozen run mismatch')
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    params = dict(seed=17, temperature=0.4, max_tokens=384, stop=[tok.eos_token_id])
    questions = [json.loads(l) for l in source.read_text().splitlines()]
    if len(questions) != 144 or len({q['id'] for q in questions}) != 144:
        raise ValueError('question ID mismatch')
    prompts = []
    for q in questions:
        if set(q) != {'id','messages'} or [m['role'] for m in q['messages']] != ['system','user']:
            raise ValueError('non-blind input')
        text = tok.apply_chat_template(q['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts.append(tok.encode(text, add_special_tokens=False))
    service = trio.ServiceClient(api_key=os.environ['PYTRIO_API_KEY'])
    out = args.output; out.mkdir(parents=True, exist_ok=False)
    record = dict(dataset=manifest['dataset'], manifest_sha256=sha(root/'manifest.json'), questions_sha256=sha(source), model=model,
                  checkpoint=cp['sampler'], step=cp['step'], tokenizer=config['tokenizer'], params=params, enable_thinking=False,
                  started_utc=datetime.now(timezone.utc).isoformat(), training_steps=0, versions={k:version(k) for k in ['pytrio','transformers']})
    (out/'config.json').write_text(json.dumps(record, indent=2)+'\n')
    for arm,path in [('base',None),('lora',cp['sampler'])]:
        client = service.create_sampling_client(base_model=model,model_path=path)
        with (out/f'{arm}.jsonl').open('x') as f:
            # Queue independent prompts in small groups, preserving frozen output order.
            for start in range(0,len(prompts),8):
                group = prompts[start:start+8]
                futures = [client.sample(trio.ModelInput.from_ints(ids),num_samples=1,sampling_params=trio.SamplingParams(**params)) for ids in group]
                for idx,(ids,future) in enumerate(zip(group,futures),start):
                    resp=future.result(); seq=resp.sequences[0]; tokens=list(seq.tokens)
                    if resp.input_tokens!=len(ids) or len(tokens)!=len(seq.logprobs): raise ValueError('sampling alignment')
                    raw=tok.decode(tokens[:-1] if tokens[-1:]==[tok.eos_token_id] else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    f.write(json.dumps(dict(id=questions[idx]['id'], raw=raw, prompt_ids=ids,tokens=tokens,logprobs=list(seq.logprobs)),ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
        print(f'{arm}: {len(prompts)} first responses archived',flush=True)


if __name__=='__main__': main()
