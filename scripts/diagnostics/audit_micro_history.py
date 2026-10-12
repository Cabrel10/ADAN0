"""Read-only Git evidence for capital/PPO changes; no causal inference from dates."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import yaml

FIELDS=re.compile(r'exposure_range|max_position_size_pct|min_order_value_usdt|risk_per_trade|initial_capital|max_concurrent_positions|commission|slippage|reward|action|transition|capital_tier',re.I)

def git(*args):return subprocess.check_output(['git',*args],text=True)
def extract(config):
    result={}
    def walk(value,path=''):
        if isinstance(value,dict):
            for k,v in value.items():walk(v,path+'.'+str(k))
        elif isinstance(value,list) and path=='.capital_tiers':
            for i,v in enumerate(value):walk(v,path+'.'+str(i))
        elif FIELDS.search(path) and not re.search(r'secret|key|password|token',path,re.I):result[path]=value
    walk(config or {})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if not a.output.resolve().is_relative_to(Path('/home/ubuntu/webapp')):raise ValueError('Outside workspace')
    revisions=git('log','spot-contract-evidence-2026-10-09','--format=%H|%aI|%s','--','config/config.yaml').splitlines()
    history=[]
    for line in revisions:
        commit,date,subject=line.split('|',2)
        try:before=yaml.safe_load(git('show',commit+'^:config/config.yaml'))
        except subprocess.CalledProcessError:before={}
        after=yaml.safe_load(git('show',commit+':config/config.yaml'))
        old,new=extract(before),extract(after)
        changes={key:{'before':old.get(key),'after':new.get(key)} for key in sorted(set(old)|set(new)) if old.get(key)!=new.get(key)}
        if changes:
            parents=git('rev-list','--parents','-n','1',commit).split()
            parent=parents[1] if len(parents)>1 else None
            diff=git('diff',parent,commit,'--','config/config.yaml') if parent else git('show','--format=',commit,'--','config/config.yaml')
            snippets=[v for v in diff.splitlines() if v.startswith(('+','-')) and FIELDS.search(v) and not re.search(r'secret|api.key|password',v,re.I)]
            history.append({'commit':commit,'parent':parent,'authored_at':date,'subject':subject,
                'changes':changes,'exact_changed_lines':snippets})
    env_history=git('log','spot-contract-evidence-2026-10-09','--format=%H|%aI|%s','--',
        'src/adan_trading_bot/environment/multi_asset_chunked_env.py','src/adan_trading_bot/environment/reward_calculator.py').splitlines()
    report={'config_history':history,'environment_commit_history':env_history,
        'current_ppo_environment_exists':Path('src/adan_trading_bot/environment/multi_asset_chunked_env.py').is_file(),
        'pivot_commit':git('log','spot-contract-evidence-2026-10-09','--format=%H|%aI|%s','--grep=System.One','--grep=system-one').splitlines(),
        'conclusion':'Temporal changes are evidence of edits only, not causal proof. PPO code was not removed. Last functional version requires a runnable probe; no 500K authorization.',
        'test_touched':False}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({'configuration_changes':len(history),'environment_commits':len(env_history)},indent=2))
if __name__=='__main__':main()
