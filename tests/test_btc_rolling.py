from pathlib import Path
import json
from types import SimpleNamespace
import pytest
from adan_trading_bot.training.btc_rolling import Rolling, period, risk_record


def test_calendar_coverage():
    starts = [period(k)[0] for k in range(24)]
    assert len(set(starts)) == 24
    assert [t.year for t in starts[:4]] == [2020,2021,2020,2021]
    assert {d.month for d in starts if d.year==2020} == set(range(1,13))
    assert period(24)==period(0)
    assert str(period(23)[1].date())=='2022-01-01'


def sample(before, nav):
    return dict(before={'equity':before},equity=nav,drawdown=0.,fee_delta=0.,
                closed=False,risk_terminal=False)


def test_immediate_risk_from_closing_equity():
    guard = Rolling()
    assert guard.mark(sample(20.5,25)) is None
    assert guard.mark(sample(25,20))=='20 pct risk stop'
    assert guard.count==2


def test_linked_drawdown_survives_monthly_reset():
    guard = Rolling()
    assert guard.mark(sample(20.5,18)) is None
    assert guard.mark(sample(20.5,18))=='20 pct risk stop'
    assert guard.chain == pytest.approx(18*18/20.5)


def block(p, fills=0, dd=0):
    def row(j):
        return dict(legal=[True,True,False,False,True],choice=4 if j<fills else 0,
            probabilities=[1-p,p*.3,0,0,p*.7],deterministic_choice=0,linked_dd=dd)
    return [row(j) for j in range(1000)]


def test_legal_exploration_is_not_deterministic_collapse():
    g=Rolling()
    for _ in range(5):
        result=g.observe(block(.002,2),dict(status='PASS'))
    assert result['entry']['expected']==pytest.approx(10)
    assert result['entry']['sampled']==10
    assert result['warnings']==['no deterministic entry']
    assert not result['stop']


@pytest.mark.parametrize('p,reason',[(.00001,'absent entry mass'),(.005,'unsampled entry')])
def test_no_sampling_stops_after_first_full_window(p,reason):
    g=Rolling()
    for _ in range(4):
        assert not g.observe(block(p),dict(status='PASS'))['stop']
    assert g.observe(block(p),dict(status='PASS'))['stop']==[reason]


def test_critic_checks_roll_each_thousand():
    g=Rolling()
    for status in ['PASS','FAIL','FAIL','FAIL','FAIL']:
        assert not g.observe(block(.004,4,.11),dict(status=status))['stop']
    assert g.observe(block(.004,4,.11),dict(status='FAIL'))['stop']==['critic failure and drawdown']


def test_evidence_before_mid_rollout_stop(tmp_path):
    model=SimpleNamespace(num_timesteps=82,_n_updates=0,save=lambda f:Path(f).write_bytes(b'archive'))
    with pytest.raises(RuntimeError,match='risk stop'):
        risk_record(tmp_path,model,[sample(21,16)],'20 pct risk stop')
    path=tmp_path/'stop_000082'
    assert json.loads((path/'stop.json').read_text())['partial']
    assert not (path/'gate.json').exists()
    assert (path/'ledger.jsonl').is_file()
