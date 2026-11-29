"""EC-CARL and its four ablation variants."""

import math

from .ec_carl import rank_shared
from .ec_carl_native_constrained import select_native
from .ec_carl_constrained import rank_constrained

VARIANTS = ("full_global", "simple_difference", "no_controls", "no_ordinal", "no_constraints")


def select_confirmatory(ids,scores,peers,controls,*,k=10,variant='full_global'):
    if variant not in VARIANTS:raise ValueError('unknown selector')
    if k<1 or len(set(ids))!=len(ids):raise ValueError('invalid K or duplicate candidates')
    if any(not math.isfinite(float(v)) for arm in scores.values() for v in arm.values()):raise ValueError('nonfinite score')
    ids=tuple(sorted(ids));controls=tuple(dict.fromkeys(controls))
    if variant=='full_global':
        selected,rows,audit=select_native(ids,scores,peers,controls,k=k,variant='full')
        return selected,rows,{**audit,'experimental_variant':variant}
    initial,rows=rank_shared(ids,scores,peers,k=k)
    base={r['chunk_id']:r['base'] for r in rows};actual_k=len(initial)
    audit={'experimental_variant':variant,'requested_k':k,'actual_k':actual_k}
    if not actual_k:return (),rows,audit
    if variant=='simple_difference':
        eligible=[i for i in ids if base[i]>0]
        lowbase,highbase=min(base[i] for i in eligible),max(base[i] for i in eligible)
        active=len(controls)>=2
        raw={i:scores['authentic'].get(i,0.)-sum(scores[a].get(i,0.) for a in controls)/len(controls) for i in eligible} if active else dict.fromkeys(eligible,0.)
        low,high=min(raw.values()),max(raw.values())
        values={i:.5*((base[i]-lowbase)/(highbase-lowbase) if highbase>lowbase else 0.)+
            .5*((raw[i]-low)/(high-low) if high>low and scores['authentic'].get(i,0.)>0 else 0.) for i in eligible}
        selected=tuple(sorted(eligible,key=lambda i:(-values[i],i))[:actual_k])
        audit.update(comparative_signal_active=active,raw_difference=raw,fusion_scores=values)
    else:
        contrast = {"no_controls": "target_only", "no_ordinal": "raw_scores", "no_constraints": "controls"}[variant]
        selected, _, _, selection = rank_constrained(
            ids, base, scores, peers, controls, k=k, contrast=contrast,
            constrained=variant != "no_constraints",
        )
        audit.update(selection)
    position={i:n+1 for n,i in enumerate(selected)}
    return selected,[{**r,'selected':r['chunk_id'] in position,'selection_rank':position.get(r['chunk_id'])} for r in rows],audit
