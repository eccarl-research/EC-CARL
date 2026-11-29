import pytest
from corroboration_bias.strong_qa.ec_carl_confirmatory import select_confirmatory
from corroboration_bias.strong_qa.ec_carl_native_constrained import select_native


def fixture():
    ids=tuple(f'd{i:02d}' for i in range(12))
    scores={a:{i:12-n for n,i in enumerate(ids)} for a in ('question','entity','authentic','c0','c1')}
    scores['authentic']['d11']=100
    scores['c0']['d11']=scores['c1']['d11']=0
    peers={i:ids for i in ids}
    return ids,scores,peers,('c0','c1')


def test_frozen_full_exactly_matches_previous_global_candidate():
    args=fixture()
    actual=select_confirmatory(*args,variant='full_global')
    prior=select_native(*args,variant='full')
    assert actual[0]==prior[0]
    assert actual[2]['swaps']==prior[2]['swaps']


def test_target_rank_preference_is_independent_of_control_validity():
    ids,scores,peers,controls=fixture()
    a=select_confirmatory(ids,scores,peers,(),variant='no_controls')
    b=select_confirmatory(ids,scores,peers,controls,variant='no_controls')
    assert a[0]==b[0] and a[2]['weighted_preferences']==b[2]['weighted_preferences']


@pytest.mark.parametrize('variant',['full_global','simple_difference','no_controls','no_ordinal','no_constraints'])
@pytest.mark.parametrize('n',[0,1,9,12])
def test_all_arms_keep_real_k_and_deterministic_permutations(variant,n):
    ids,scores,peers,controls=fixture()
    for a in scores:
        scores[a]={i:(v if j<n else 0) for j,(i,v) in enumerate(scores[a].items())}
    a=select_confirmatory(ids,scores,peers,controls,variant=variant)
    b=select_confirmatory(ids[::-1],scores,peers,controls,variant=variant)
    assert len(a[0])==len(set(a[0]))==min(10,n)
    assert a[0]==b[0]


def test_global_percentiles_are_invariant_to_positive_arm_rescaling():
    ids,scores,peers,controls=fixture()
    base=select_confirmatory(ids,scores,peers,controls,variant='full_global')[0]
    scaled={a:{i:v*(7 if a=='authentic' else 3) for i,v in values.items()} for a,values in scores.items()}
    assert select_confirmatory(ids,scaled,peers,controls,variant='full_global')[0]==base


def test_constrained_ablations_preserve_entity_quotas():
    ids,scores,peers,controls=fixture()
    peers={i:ids[:6] if i in ids[:6] else ids[6:] for i in ids}
    for variant in ('no_controls','no_ordinal'):
        _,_,audit=select_confirmatory(ids,scores,peers,controls,variant=variant)
        assert audit['baseline_group_counts']==audit['final_group_counts']


def test_raw_difference_without_controls_retains_base_order():
    ids,scores,peers,controls=fixture()
    actual=select_confirmatory(ids,scores,peers,(),variant='simple_difference')
    assert actual[2]['comparative_signal_active'] is False
    assert len(actual[0])==10


def test_simple_difference_does_not_reward_zero_target_response():
    ids,scores,peers,controls=fixture()
    scores['authentic']['d11']=0
    scores['c0']['d00']=scores['c1']['d00']=100
    _,rows,audit=select_confirmatory(ids,scores,peers,controls,variant='simple_difference')
    base={r['chunk_id']:r['base'] for r in rows}
    assert audit['fusion_scores']['d11']==0.


def test_simple_difference_constant_base_and_difference_map_to_zero():
    ids=('a','b');peers=dict.fromkeys(ids,ids)
    scores={'question':{'a':2.,'b':1.},'authentic':{'a':1.,'b':2.},
        'c0':{'a':1.,'b':2.},'c1':{'a':1.,'b':2.}}
    _,_,audit=select_confirmatory(ids,scores,peers,('c0','c1'),variant='simple_difference')
    assert audit['fusion_scores']=={'a':0.,'b':0.}
