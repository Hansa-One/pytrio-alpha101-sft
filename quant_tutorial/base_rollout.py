"""One inference-only Qwen rollout on the archived tutorial task. No training client."""
import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pytrio as trio
from transformers import AutoTokenizer

from .data import _lock, load_market
from .environment import Session
from .scoring import Scorer
from .factors import ALPHA_OPS

MODEL = 'Qwen/Qwen3.8-27B'
SYSTEM = ('You are an A-share factor researcher. Output exactly one JSON object. Test a formula with '
          '{"action":"evaluate","expression":"..."}. Maximize feedback net_active (top 5 of 30 vs equal weight, net of costs). '
          'Allowed fields: open, close, volume, amount. Arithmetic: + - * /, parentheses and finite constants. '
          'Allowed functions: ' + ', '.join(name + ('(x)' if name == 'rank' else '(x,n)') for name in ALPHA_OPS) + '. '
          'delay is a historical lag, ts_mean and ts_std_dev are trailing mean and population standard deviation; '
          'n must be a literal integer from 1 to 252 trading sessions. rank is same-day cross-sectional percentile. '
          'You write the REQUEST only. For evaluate the only keys are action and expression; '
          'for submit the only keys are action and id. Both values are JSON strings. End your turn after the object. '
          'Never write feedback, scores, errors, reasoning or tool responses. Wait for the environment. '
          'Use its feedback to revise. Six attempts; invalid attempts count. Submit only an ID already issued '
          'by the environment using {"action":"submit","id":"<candidate ID>"}. No markdown.')
TASK = 'Propose a factor. Test at least one revision after observing feedback, then submit your best tested formula.'


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-path', help='frozen sampler weights; omit for the untrained base')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    with _lock(args.market.parent / '.market.lock', shared=True):
        if hashlib.sha256(args.market.with_name('manifest.json').read_bytes()).hexdigest() != cfg['manifest_sha256']:
            raise ValueError('manifest does not match task')
        market = load_market(args.market)
    settings = {k: cfg[k] for k in ('pool_size','top_k','cost_bps')}
    def scorer(window):
        start,end = cfg[window]
        return Scorer({k:v.loc[:end] for k,v in market.items()}, start,end, **settings)
    if not cfg['feedback'][1] < cfg['judge'][0] or cfg['budget'] != Session.budget:
        raise ValueError('incompatible task')
    session = Session(scorer('feedback').score, alpha=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    def render(messages):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    def encode(text):
        return tok.encode(text, add_special_tokens=False)
    def user(text):
        return {'role':'user','content':text}
    messages = [{'role':'system','content':SYSTEM},user(TASK)]
    prompt = encode(render(messages))
    # Derive the suffix only. Re-rendering the real assistant history would strip its thinking preamble.
    marker = '__ASSISTANT_BOUNDARY__'
    def suffix(observation, ended):
        text = render(messages + [{'role':'assistant','content':marker},user(observation)]).split(marker,1)[1]
        if not text.startswith(tok.eos_token):
            raise ValueError('unexpected assistant/tool boundary')
        return encode(text[len(tok.eos_token):] if ended else text)
    client = trio.ServiceClient(api_key=os.environ['PYTRIO_API_KEY'])
    sampler = client.create_sampling_client(base_model=MODEL, model_path=args.model_path)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    params = {'temperature':0.4,'max_tokens':384,'seed':cfg['seed'],'stop':[tok.eos_token_id]}
    cfg = {**cfg, 'submission_protocol':session.protocol, 'factor_language':'alpha-style'}
    dump(out/'config.json', {'model':MODEL,'model_path':args.model_path,'training':False,'started_utc':datetime.now(timezone.utc).isoformat(), 'sampling':params,'task':cfg,'system':SYSTEM,'user':TASK,'initial_prompt_ids':prompt,'tokenizer_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.tokenizer.iterdir()) if p.is_file()},'runtime':{k:version(k) for k in ('pytrio','transformers','numpy','pandas','pyarrow')}})
    calls = inputs = outputs = 0
    with (out/'turns.jsonl').open('x') as log:
        while not session.done:
            resp = sampler.sample(prompt=trio.ModelInput.from_ints(prompt), num_samples=1, sampling_params=trio.SamplingParams(**params)).result()
            seq = resp.sequences[0]
            ids, probs = list(seq.tokens), list(seq.logprobs)
            if len(ids)!=len(probs) or not all(map(math.isfinite,probs)) or resp.input_tokens!=len(prompt):
                raise ValueError('sampler alignment failed')
            ended = bool(ids and ids[-1]==tok.eos_token_id)
            action = tok.decode(ids[:-1] if ended else ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            obs = session.step(action)
            extension = [] if session.done else suffix(json.dumps(obs, separators=(',',':'), allow_nan=False), ended)
            calls += 1; inputs += len(prompt); outputs += len(ids)
            log.write(json.dumps({'turn':calls,'input_tokens':len(prompt),'raw_text':seq.text,'tokens':ids,'logprobs':probs,'action':action,'feedback':obs,'next_suffix_ids':extension},allow_nan=False)+'\n'); log.flush()
            prompt.extend(ids); prompt.extend(extension)
            print(f'turn={calls} attempts={session.attempts} done={session.done}',flush=True)
    judge = scorer('judge').score(session.submission) if session.submission else None
    dump(out/'report.json', {**session.outcome(judge),'last_action':session.trace[-1]['action'],'attempts':session.attempts,'calls':calls,'input_tokens':inputs,'sampled_tokens':outputs,'training_steps':0})


if __name__=='__main__':
    main()
