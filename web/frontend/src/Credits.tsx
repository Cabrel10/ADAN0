type R=Record<string,any>
const stamp=(t:number)=>new Date(t*1000).toISOString().slice(5,16).replace('T',' ')
const span=(m:number)=>Math.floor(m/60)+' h '+String(m%60).padStart(2,'0')
export function timing(d:R,x:R){
 const limit=d.phase===4?1500:100
 const i=x.s-d.events[0].s
 const left=(d.cut||d.halt?d.n:limit)-1-i
 const delays=(x.b.slice(7,10) as number[]).filter(n=>n>0).map(n=>Math.round(n*576))
 const exhausted=!x.free&&x.a===0&&!x.b[4]&&x.b[6]>=.999
 const after=delays.length>0&&delays[0]>left
 return {left,delays,exhausted,after,renew:!delays.length?'—':after?'Hors épisode':span(delays[0]*5)}
}
export default function Credits({x,d}:{x:R,d:R}){
 const {left,delays,exhausted,after}=timing(d,x)
 const available=Math.round(3*x.b[5])
 const prior=d.events.slice(0,x.s-d.events[0].s+1)
 const blocked=prior.filter((e:R)=>e.a===0&&!e.free&&e.b[6]>=.999&&!e.b[4])
 const ppo=prior.filter((e:R)=>e.a===1&&e.e==='executed').length
 const ex=d.trades.filter((v:R)=>v.source==='Exercice').length
 return <div className="creditTrace">
 <strong>{x.b[4]?'Protection de risque':exhausted?'WAIT imposé · aucun ordre tenté':x.b[14]?'Position en cours · crédit réservé':available+' / 3 crédits libres'}</strong>
 <div>{ex} entrée(s) préparée(s) · {ppo} achat(s) PPO · {blocked.length} pas bloqués par quota</div>
 {exhausted&&<div className="creditWarn">{after?'Aucun crédit avant la fin de cet épisode':'Premier crédit dans '+span(delays[0]*5)} · {left===0?'dernier pas':left+' pas restants'}</div>}
 {delays.map((v,i)=><div className="creditRow" key={i} title={'Clôture comptée le '+stamp(x.t+300*(v-576))+' UTC'}>
 <b>#{i+1}</b><progress max={576} value={576-v}/><span>{span(v*5)} · {stamp(x.t+300*v)} UTC</span></div>)}
 {delays.length>0&&<small>Retour théorique à +48 h par clôture. Le reset ouvre un autre épisode.</small>}
 </div>
}
