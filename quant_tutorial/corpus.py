"""Offline alpha-intent-v1 corpus builder and evaluator. Never calls a model."""
import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd

from .factors import FactorError, compile_factor
from .semantic_exam import ALPHA_SYSTEM

VERSION = 'alpha-intent-v1'
MODEL = 'Qwen/Qwen3.8-27B'
FIELDS = {'close': '收盘价', 'open': '开盘价', 'volume': '成交量', 'amount': '成交额'}
PARAMS = ((2, 2), (3, 5), (4, 2), (5, 3), (7, 7), (9, 4))
SEEDS = (4109, 7907)
RTOL, ATOL = 1e-8, 1e-10
TRAIN_FILE = 'train/messages.jsonl'
TEST_FILE = 'blind/questions.jsonl'
KEY_FILE = 'evaluator/keys.jsonl'


@dataclass(frozen=True)
class Family:
    formula: str
    first: str
    second: str
    oracle: object


def avg(x, n): return x.rolling(n).mean()
def sd(x, n): return x.rolling(n).std(ddof=0)
def rank(x): return x.rank(axis=1, method='average', pct=True)
def ratio(x, y): return x.div(y.replace(0, np.nan))
def change(x, n): return ratio(x, x.shift(n)) - 1


# Independent pandas oracles do not parse or execute the DSL reference string.
TRAIN = {
    'level_change': Family('{x}-delay({x},{n})', '计算各股今天的{X}减去{n}个交易日前的{X}。', '求各股{X}过去{n}个交易日的绝对变化量（今值减当时的值，不取绝对值函数）。', lambda x,y,n,k: x.diff(n)),
    'simple_return': Family('{x}/delay({x},{n})-1', '输出各股{X}相对{n}个交易日前的简单增长率，小数表示。', '以{n}个交易日前的{X}为基数，计算今天{X}的相对增长幅度，不乘100。', lambda x,y,n,k: change(x,n)),
    'rolling_level': Family('ts_mean({x},{n})', '对每只股票求含今天在内的最近{n}日{X}算术平均数。', '将各股最近{n}个交易日的{X}等权平均，截止今天。', lambda x,y,n,k: avg(x,n)),
    'rolling_dispersion': Family('ts_std_dev({x},{n})', '求每只股票截至今天最近{n}个交易日的{X}总体标准差。', '衡量近{n}日{X}数值的离散程度，用总体标准差，包含今天。', lambda x,y,n,k: sd(x,n)),
    'rank_growth': Family('rank({x}/delay({x},{n})-1)', '按各股{X}相对{n}日前的简单增长率，求当天的跨股百分位名次。', '先求每只股票的{n}日{X}增长率，再在同一天按这个值求百分位排名。', lambda x,y,n,k: rank(change(x,n))),
    'historical_mean': Family('delay(ts_mean({x},{n}),{k})', '输出截至{k}个交易日前、往前共{n}日的{X}算术均值。', '回到{k}日前，在那一天求包括那一天的最近{n}日{X}均值，作为今天的输出。', lambda x,y,n,k: avg(x.shift(k),n)),
    'mean_rank': Family('ts_mean(rank({x}),{n})', '逐日将{X}在股票间转为百分位名次，再将各股名次在最近{n}日取均值。', '对每只股票，把过去{n}个交易日（含今天）每日{X}的截面百分位排名做算术平均。', lambda x,y,n,k: avg(rank(x),n)),
    'rank_mean': Family('rank(ts_mean({x},{n}))', '先求各股含今天的{n}日{X}均值，再按这个数求今天的跨股百分位排名。', '以每只股票最近{n}日的平均{X}作为比较指标，输出当日各股的百分位名次。', lambda x,y,n,k: rank(avg(x,n))),
    'scaled_level': Family('{x}/ts_mean(delay({x},1),{n})', '以今天的{X}除以此前{n}日的均值，分母截至昨天。', '输出当日{X}与其历史均值的比值，均值只取今天之前的{n}个交易日。', lambda x,y,n,k: ratio(x,avg(x.shift(1),n))),
    'growth_dispersion': Family('ts_std_dev({x}/delay({x},{n})-1,{k})', '每天求{X}的{n}日增长率，再输出截至当日的最近{k}个增长率的总体标准差。', '观察最近{k}日内增长率的总体波动，每个增长率都以各自{n}日前的{X}为基数。', lambda x,y,n,k: sd(change(x,n),k)),
    'rank_gap': Family('rank({x})-rank(delay({y},{n}))', '先分别求今天{X}和{n}个交易日前{Y}在股票间的百分位排名；取前者减后者。', '用当前{X}的跨股百分位减去{n}日前{Y}的跨股百分位，不对原始字段作差。', lambda x,y,n,k: rank(x)-rank(y.shift(n))),
    'rank_growth_drift': Family('rank({x}/delay({x},{n})-1)-delay(rank({x}/delay({x},{n})-1),{k})', '每天按{X}相对各自{n}日前的简单增长率做跨股百分位排名。输出今日排名减{k}日前排名。', '求各股名次自{k}个交易日前到今天的变化；每天的名次按该股{n}日{X}简单增长率在当天股票间计算。', lambda x,y,n,k: rank(change(x,n)).diff(k)),
}

BLIND = {
    'centered_rank_dispersion': Family('ts_std_dev(rank({x})-rank({y}),{n})', '每天分别对{X}和{Y}做截面百分位排名，取前者减后者；求这个差在最近{n}日的总体标准差。', '按日构造{X}名次与{Y}名次之差（次序为前减后，名次为当日跨股百分位）。输出各股最近{n}个差值的总体标准差。', lambda x,y,n,k: sd(rank(x)-rank(y),n)),
    'rank_of_surprise': Family('rank({x}/ts_mean(delay({x},{k}),{n}))', '将今日{X}除以截止{k}日前的{n}日平均{X}。按每股所得比值求今日跨股百分位。', '今日的比较指标为{X}相对于历史水平的倍数；历史水平取{k}个交易日前结束的{n}日均值。返回倍数的截面百分位名次。', lambda x,y,n,k: rank(ratio(x,avg(x.shift(k),n)))),
    'smooth_scaled_growth': Family('ts_mean({x}/delay({x},{n})-1,{k})', '每天计算各股{X}距其{n}个交易日前的相对增长率，再平均最近{k}个这样的值。', '输出过去{k}个交易日（含今日）的平均增长率，每个增长率使用当时{X}与其{n}日前的比值减一。', lambda x,y,n,k: avg(change(x,n),k)),
    'lagged_dispersion_spread': Family('rank(ts_std_dev({x},{n}))-rank(delay(ts_std_dev({y},{n}),{k}))', '取两种截面百分位之差：今日{X}的{n}日总体标准差排名，减去{k}日前{Y}的{n}日总体标准差排名。', '在今天按各股{X}近{n}日总体标准差排名；在{k}日前按各股{Y}截至当时的{n}日总体标准差排名。用第一个百分位减第二个。', lambda x,y,n,k: rank(sd(x,n))-rank(sd(y,n).shift(k))),
    'change_of_smoothed_rank': Family('ts_mean(rank({x}),{n})-delay(ts_mean(rank({x}),{n}),{k})', '先求每日{X}的截面百分位，再求每只股票这些名次的{n}日均值。输出今天的均值减{k}日前的均值。', '我要比较过去{k}日平滑名次的变化（今天减当时）。平滑名次指截至相应日期的{n}个日度{X}截面百分位名次的算术平均。', lambda x,y,n,k: avg(rank(x),n).diff(k)),
    'ratio_of_dispersions': Family('ts_std_dev({x},{n})/delay(ts_std_dev({x},{n}),{k})', '取今日{X}的{n}日总体标准差，除以{k}日前用同样窗口算出的总体标准差。', '输出{X}的波动水平相对{k}个交易日前的倍数（不减一）。两个水平都用截至相应当天的{n}日总体标准差。', lambda x,y,n,k: ratio(sd(x,n),sd(x,n).shift(k))),
}


def panel(seed):
    rng = np.random.default_rng(seed)
    frames = {f: pd.DataFrame(rng.integers(1, 50, (42, 7)).astype(float),
                              index=pd.bdate_range('2020-01-01', periods=42), columns=list('ABCDEFG')) for f in FIELDS}
    for i, frame in enumerate(frames.values()):
        frame.iloc[14+i, i] = np.nan
        frame.iloc[20:26, 5] = 6
        frame.iloc[28, 1:4] = 3
    return frames


def same(a,b):
    return np.allclose(a,b,equal_nan=True,rtol=RTOL,atol=ATOL)


def structural_key(expr):
    tree = ast.parse(expr, mode='eval')
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FIELDS: node.id = 'FIELD'
        elif isinstance(node, ast.Constant): node.value = 1
    return ast.dump(tree)


def packed(obj): return json.dumps(obj, ensure_ascii=False, separators=(',',':'), allow_nan=False)
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read_rows(path): return [json.loads(line) for line in path.read_text().splitlines()]


def build(root):
    batches = {k: [] for k in (TRAIN_FILE,TEST_FILE,KEY_FILE)}
    ids, prompts, formulas = set(), set(), set()
    structure = {'train':set(), 'blind':set()}
    panels = [panel(seed) for seed in SEEDS]
    for split, families in [('train',TRAIN), ('blind',BLIND)]:
        for family, spec in families.items():
            for fi, (x,y) in enumerate([('volume','amount'), ('amount','volume'), ('open','close'), ('close','open')]):
                for pi,(n,k) in enumerate(PARAMS):
                    wording = spec.first if (pi+fi)%2 == 0 else spec.second
                    q = wording.format(X=FIELDS[x],Y=FIELDS[y],n=n,k=k)
                    expr = spec.formula.format(x=x,y=y,n=n,k=k)
                    ident = hashlib.sha256(q.encode()).hexdigest()[:20]
                    factor = compile_factor(expr,alpha=True)
                    if ident in ids or q in prompts or factor.key in formulas: raise ValueError('duplicate sample')
                    ids.add(ident); prompts.add(q); formulas.add(factor.key); structure[split].add(structural_key(expr))
                    for m in panels:
                        expected = spec.oracle(m[x],m[y],n,k)
                        if not np.isfinite(expected).any().any() or not same(factor.evaluate(m),expected):
                            raise ValueError(f'oracle mismatch: {family}, {ident}')
                    messages = [{'role':'system','content':ALPHA_SYSTEM}, {'role':'user','content':q}]
                    if split == 'train':
                        messages.append({'role':'assistant','content':packed({'expression':expr})})
                        batches[TRAIN_FILE].append({'id':ident,'messages':messages})
                    else:
                        batches[TEST_FILE].append({'id':ident,'messages':messages})
                        batches[KEY_FILE].append(dict(id=ident,family=family,x=x,y=y,n=n,k=k,expression=expr))
    if structure['train'] & structure['blind']: raise ValueError('operator skeleton shared across splits')
    root.mkdir(parents=True,exist_ok=False)
    for name,rows in batches.items():
        random.Random(719).shuffle(rows)
        p=root/name; p.parent.mkdir(); p.write_text(''.join(packed(row)+'\n' for row in rows))
    manifest = dict(dataset=VERSION,model=MODEL, task='single-turn expressible intent to strict alpha-style JSON',
                    files={f:{'rows':len(rows),'sha256':digest(root/f)} for f,rows in batches.items()},
                    families={'train':len(TRAIN),'blind':len(BLIND)}, operator_skeleton_overlap=0,
                    panels=list(SEEDS),rtol=RTOL,atol=ATOL, versions={'numpy':np.__version__,'pandas':pd.__version__},
                    system_sha256=hashlib.sha256(ALPHA_SYSTEM.encode()).hexdigest(),
                    source_sha256={f:digest(Path(__file__).with_name(f)) for f in ('corpus.py','factors.py','semantic_exam.py')},
                    evaluation={'primary':'first untouched response, valid JSON and DSL, all values match on both panels',
                                'diagnostic':'same rule after removing at most one enclosing ```json newline fence',
                                'comparison':'base and LoRA, identical questions, prompt, native tokenizer/template, thinking disabled, seed 17, temperature 0.4, max_tokens 384, one completion, no retries or feedback'})
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')


def parse_answer(raw):
    def unique(pairs):
        d=dict(pairs)
        if len(d)!=len(pairs): raise ValueError('duplicate key')
        return d
    try:
        obj=json.loads(raw,object_pairs_hook=unique)
    except (ValueError,RecursionError): return 'invalid_format', None
    if not isinstance(obj,dict) or set(obj)!={'expression'} or not isinstance(obj['expression'],str): return 'invalid_format',None
    try: return None,compile_factor(obj['expression'],alpha=True)
    except FactorError: return 'invalid_dsl',None


def score(root, predictions):
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest['dataset']!=VERSION or any(digest(root/p)!=v['sha256'] for p,v in manifest['files'].items()):
        raise ValueError('dataset fingerprint mismatch')
    if any(digest(Path(__file__).with_name(p))!=v for p,v in manifest['source_sha256'].items()):
        raise ValueError('use the frozen scoring code revision')
    keys={r['id']:r for r in read_rows(root/KEY_FILE)}
    prompts=read_rows(root/TEST_FILE); rows=read_rows(predictions)
    if (set(keys)!={r['id'] for r in prompts} or len(rows)!=len(keys) or {r['id'] for r in rows}!=set(keys)
            or any(not isinstance(r.get('raw'),str) for r in rows)):
        raise ValueError('one raw response required per blind ID; do not drop failures')
    panels=[panel(seed) for seed in SEEDS]
    totals=Counter(); families={}
    for row in rows:
        key=keys[row['id']]; family=key['family']; raw=row['raw']; text=raw.strip()
        fenced=text.startswith('```json\n') and text.endswith('\n```') and text.count('```')==2
        status,factor=parse_answer(text[8:-4] if fenced else raw)
        if factor is not None:
            matches=all(same(factor.evaluate(m),BLIND[family].oracle(m[key['x']],m[key['y']],key['n'],key['k'])) for m in panels)
            status='correct_values' if matches else 'wrong_values'
        strict='invalid_format' if fenced else status
        for counter in (totals,families.setdefault(family,Counter())):
            counter['total']+=1; counter['strict_'+strict]+=1; counter['body_'+status]+=1
    return {'dataset':VERSION,'all':totals,'families':families}


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('build').add_argument('root',type=Path)
    s=sub.add_parser('score');s.add_argument('root',type=Path);s.add_argument('predictions',type=Path)
    a=parser.parse_args()
    if a.cmd=='build': build(a.root)
    else: print(json.dumps(score(a.root,a.predictions),indent=2))


if __name__=='__main__': main()
