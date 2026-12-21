import Credits,{timing} from './Credits'
import Workflow from './Workflow'
import {useEffect,useRef,useState} from 'react'
import {createChart,CrosshairMode} from 'lightweight-charts'
import './skills.css'
type Row=Record<string,any>
const names=['WAIT','ENTER','HOLD','EXIT'], phases=['','Position récente','Durée variable','Budget variable','Portefeuille complet']
const reason:Row={executed:'Achat exécuté',AGENT_CLOSE:'Sortie volontaire',stop_loss:'Stop déclenché',take_profit:'Objectif atteint',max_duration:'Expiration',prefix:'Clôture exercice',open:'En position',risk_terminal:'Arrêt de risque'}
const fmt=(n:any,k=2)=>n==null?'—':Number(n).toLocaleString('fr-FR',{minimumFractionDigits:k,maximumFractionDigits:k})
const dt=(n:number)=>n?new Date(n*1000).toISOString().slice(0,16).replace('T',' '):'—'
const tone=(x:number)=>x<0?'loss':x>0?'gain':''
const duration=(m:number)=>Math.floor(m/60)+' h '+String(m%60).padStart(2,'0')+' min'
const impact=(x:Row)=>x.rej?'Refus · '+x.e:reason[x.e]||(!x.free?(x.b[4]?'Arrêt de risque':x.b[6]>=.999?'Quota atteint':'Action imposée'):x.a===2?'Position maintenue':'Attente choisie')
const allowed=(x:Row,n=1)=>names.filter((_,i)=>+x.m[i]===n).join(' · ')||'—'
const green='#21d4ad',red='#ff7084',gold='#edb354',blue='#77acff'
async function get(k:string,signal:AbortSignal){
 const res=await fetch('/assets/flow18/'+k+'.json',{cache:'no-store',signal})
 if(!res.ok)throw Error(String(res.status))
 return res.json()
}
function Graph({d,focus,freeze,pick,manual,command}:{d:Row,focus?:Row,freeze:()=>void,pick:(x:Row)=>void,manual:boolean,command:Row}){
 const el=useRef<HTMLDivElement>(null),label=useRef<HTMLDivElement>(null),ref=useRef<Row>({})
 const [tf,F]=useState(300),[levels,L]=useState(true),[markers,M]=useState(true),[ema,E]=useState(false)
 const refFns=useRef({freeze,pick});refFns.current={freeze,pick}
 const bucket=(t:number)=>Math.floor(t/tf)*tf
 useEffect(()=>{
 const box=el.current!,g=ref.current
 const c=g.c=createChart(box,{autoSize:true,layout:{background:{color:'#0d1420'},textColor:'#a9bdd5'},grid:{vertLines:{color:'#172334'},horzLines:{color:'#1b2736'}},rightPriceScale:{scaleMargins:{top:.18,bottom:.22},borderVisible:false},timeScale:{timeVisible:true,secondsVisible:false,shiftVisibleRangeOnNewBar:false,borderVisible:false},crosshair:{mode:CrosshairMode.Normal},localization:{locale:'fr-FR'}})
 const s=g.s=c.addCandlestickSeries({borderVisible:false,upColor:green,downColor:red,wickUpColor:green,wickDownColor:red})
 g.vol=c.addHistogramSeries({priceScaleId:'vol',priceFormat:{type:'volume'},priceLineVisible:false,lastValueVisible:false})
 c.priceScale('vol').applyOptions({scaleMargins:{top:.91,bottom:0}})
 g.lines=[blue,gold,'#c7a2ff'].map((color,i)=>c.addLineSeries({color,lineWidth:1,priceLineVisible:false,lastValueVisible:i<2,lineStyle:i===2?0:2,crosshairMarkerVisible:false,title:['S','R',''][i]}))
 g.prices=[];g.key='';g.version=-1
 c.subscribeCrosshairMove(e=>{let v=e.seriesData.get(s) as any
 if(label.current)label.current.textContent=v?dt(Number(e.time))+' UTC   O '+fmt(v.open)+'   H '+fmt(v.high)+'   B '+fmt(v.low)+'   C '+fmt(v.close):'Survolez les bougies · Cliquez pour inspecter une décision'})
 c.subscribeClick(e=>{let x=g.byTime?.get(e.time);if(x)refFns.current.pick(x)})
 const pin=()=>refFns.current.freeze()
 const drag=(e:PointerEvent)=>{if(e.buttons)pin()}
 box.addEventListener('wheel',pin,{passive:true});box.addEventListener('pointermove',drag);box.addEventListener('touchstart',pin,{passive:true})
 c.timeScale().subscribeVisibleLogicalRangeChange(r=>{if(r)box.dataset.range=JSON.stringify(r)})
 return ()=>{box.removeEventListener('wheel',pin);box.removeEventListener('pointermove',drag);box.removeEventListener('touchstart',pin);c.remove()}
 },[])
 useEffect(()=>{
 const g=ref.current,c=g.c,s=g.s,scale=c.timeScale()
 const key=d.ep+'/'+tf,old=g.key===key?scale.getVisibleLogicalRange():null
 const bars:Row[]=[]
 for(const [stamp,open,high,low,close,vol,sup,res] of d.bars){
 const time=bucket(stamp),b=bars[bars.length-1]
 if(!b||time!==b.time)bars.push({time,open,high,low,close,vol,sup,res})
 else{b.high=Math.max(high,b.high);b.low=Math.min(low,b.low);Object.assign(b,{close,sup,res,vol:b.vol+vol})}
 }
 s.setData(bars)
 g.vol.setData(bars.map(b=>({time:b.time,value:b.vol,color:b.close>=b.open?'#1d665f':'#783c50'})))
 let avg=bars[0].close
 g.lines.forEach((line:any,i:number)=>line.setData((i===2?ema:levels)?bars.map(b=>({time:b.time,value:i===0?b.sup:i===1?b.res:avg+=(b.close-avg)*2/21})).slice(i===2?19:0):[]))
 const dots:Row[]=[]
 g.byTime=new Map()
 const seen=new Set()
 let lastForced=false;for(const x of d.events){const prevForced=lastForced;lastForced=!x.free;
 let time=bucket(x.t);const prev=g.byTime.get(time);if(!prev||x.rej||reason[x.e]||(!reason[prev.e]&&x.free))g.byTime.set(time,x)
 if(markers&&x.rej){dots.push({time,position:'aboveBar',shape:'square',size:1,color:red,text:'Refus'});continue}
 if(!markers||seen.has(time)||x.a===1||x.a===3)continue
 if(!x.free&&prevForced)continue
 seen.add(time);dots.push({time,position:'belowBar',shape:x.free?'circle':'square',size:.55,color:x.rej?red:!x.free?gold:x.a===2?'#ba94ff':'#80aaff'})
 }
 for(const t of d.trades){
 dots.push({time:bucket(t.buy),position:'belowBar',shape:'arrowUp',color:green,text:t.source==='PPO'?'E':'EX',size:1})
 if(t.sell)dots.push({time:bucket(t.sell),position:'aboveBar',shape:'arrowDown',color:red,text:t.reason==='stop_loss'?'SL':t.reason==='take_profit'?'TP':'V',size:1})
 }
 s.setMarkers(dots.sort((a,b)=>a.time-b.time))
 g.prices.forEach((l:any)=>s.removePriceLine(l));g.prices=[]
 if(focus)for(const [title,price,color] of [['TP',focus.entry*1.015,green],['Entrée',focus.entry,'#ccdbf2'],['SL',focus.entry*.992,red],['Sortie',focus.exit,'#ffacc6']])if(price)g.prices.push(s.createPriceLine({price,title,color,lineWidth:1,lineStyle:2,axisLabelVisible:true}))
 const n=bars.length,w=Math.min(n+2,innerWidth<700?32:68)
 if(g.version!==command.id&&command.id&&command.ep===d.ep){
 if(command.all)scale.fitContent()
 else{let j=(bucket(command.t)-bars[0].time)/tf;scale.setVisibleLogicalRange({from:j-w*.57,to:j+w*.43})}
 g.version=command.id
 }else if(manual&&(g.zoom||old)){scale.setVisibleLogicalRange(g.zoom||old);g.zoom=null}
 else{const width=manual&&old&&old.to>old.from?old.to-old.from:w;scale.setVisibleLogicalRange({from:n-width+4,to:n+4})}
 g.key=key;g.ready=true
 },[d,focus,manual,command,tf,levels,markers,ema])
 function zoom(k:number){const ts=ref.current.c.timeScale(),r=ts.getVisibleLogicalRange();if(r){freeze();let m=(r.from+r.to)/2,h=(r.to-r.from)*k/2;ref.current.zoom={from:m-h,to:m+h};ts.setVisibleLogicalRange(ref.current.zoom);requestAnimationFrame(()=>{ref.current.zoom=null})}}
 return <><div className="tools">{[300,900,3600,14400].map((n,i)=><button key={n} aria-pressed={tf===n} onClick={()=>F(n)}>{['5m','15m','1h','4h'][i]}</button>)}<button aria-pressed={levels} onClick={()=>L(!levels)}>Niveaux 24h</button><button aria-pressed={ema} onClick={()=>E(!ema)}>EMA 20</button><button aria-pressed={markers} onClick={()=>M(!markers)}>Actions</button><button aria-label="Zoom avant" onClick={()=>zoom(.7)}>＋</button><button aria-label="Zoom arrière" onClick={()=>zoom(1.4)}>−</button></div>
 <div ref={label} className="readout">Cliquez sur une bougie pour inspecter la décision</div><div ref={el} className="plot"/>
 <div className="key"><span style={{color:green}}>▲ Entrée · EX exercice</span><span style={{color:red}}>▼ Sortie</span><span style={{color:blue}}>● WAIT · S support</span><span style={{color:'#ba94ff'}}>● HOLD</span><span style={{color:gold}}>■ Début de blocage · R résistance</span></div></>
}

function Table({heads,rows,click}:{heads:string[],rows:any[][],click?:(j:number)=>void}){
 return <div className="ledger"><table><thead><tr>{heads.map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map((r,j)=><tr key={j} onClick={()=>click?.(j)}>{r.map((v,i)=><td key={i}>{i===0&&click?<button>{v}</button>:v}</td>)}</tr>)}</tbody></table>{!rows.length&&<p>Aucun élément dans cette sélection.</p>}</div>
}
export default function Skills({page}:{page:number}){
 const [idx,I]=useState<Row>(),[d,D]=useState<Row>(),[ep,P]=useState(0),[error,X]=useState(false),[sel,S]=useState(0),[choice,C]=useState(0),[cmd,Z]=useState<Row>({id:0}),[filter,B]=useState('Toutes'),[full,F]=useState(false)
 const [limit,N]=useState(100);const last=useRef(''),seq=useRef(0)
 useEffect(()=>{
 let live=true,id=0;const ac=new AbortController()
 async function poll(){
 try{
 for(let retry=0;retry<4&&live;retry++){
  const i=await get('index',ac.signal),e=ep||i.episodes.at(-1).ep
  const ref=i.episodes[e-1],key=e+'-'+ref.step
  if(!ep&&ref.step!==i.step)continue
  const snap=last.current===key?null:await get('e'+e,ac.signal)
  if(!live)return
  if(snap&&(snap.ep!==e||snap.step!==ref.step||snap.events.at(-1)?.s!==ref.step||snap.n!==ref.n||snap.eq!==ref.eq||snap.closed!==ref.closed)){await new Promise(ok=>setTimeout(ok,160));continue}
  i.updates=i.updates.filter((v:Row)=>v.step<=i.step)
  if(snap){D(snap);last.current=key}
  I(i);X(false);return
 }
 if(live)X(true)
 }catch{if(live)X(true)}
 finally{if(live)id=window.setTimeout(poll,4000)}
 }
 poll();return()=>{live=false;ac.abort();clearTimeout(id)}
 },[ep])
 if(!idx||!d)return <p role="status">{error?'Flux indisponible · reconnexion…':'Synchronisation du journal flow18…'}</p>
 const events:Row[]=d.events,ts:Row[]=d.trades,all:Row[]=idx.episodes,up:Row[]=idx.updates,u=up[up.length-1]||{},lastEvent=events[events.length-1],x=events.find(t=>t.s===choice)||lastEvent
 const t=ts.find(v=>v.buy===sel)||(!choice&&d.held?ts[ts.length-1]:undefined),rev=[...ts].reverse(),snap=d.bars.find((b:number[])=>b[0]===x.t)||d.bars.at(-1)
 const pin=()=>P(d.ep),jump=(time:number,all=false)=>{pin();Z({id:++seq.current,t:time,ep:d.ep,all})}
 function reset(e=0){P(e);C(0);S(0);Z({id:0})}
 function inspect(ev:Row,center=false){pin();C(ev.s);const q=ts.find(v=>v.buy<=ev.t+300&&(!v.sell||v.sell>=ev.t));S(q?.buy||0);if(center){jump(ev.t);location.hash='trades';window.scrollTo(0,0)}}
 function cycle(tr:Row){S(tr.buy);C(events.find(v=>v.t===tr.buy-300)?.s||events.find(v=>v.t>=tr.buy)?.s||0);jump(tr.buy);location.hash='trades';window.scrollTo(0,0)}
 const stale=Date.now()/1000-idx.updated>120
 const show=events.filter(e=>filter==='Toutes'||filter==='Pas par pas'||filter===names[e.a]||(filter==='Libres'&&e.free)||(filter==='Imposées'&&!e.free)||(filter==='ENTER bloqué'&&!e.m[1])||(filter==='Rejets'&&e.rej)||(filter==='Protections'&&['stop_loss','take_profit','risk_terminal','max_duration'].includes(e.e))).reverse()
 const kv=(label:string,value:any)=><div key={label} className="kv">{label}<b>{value}</b></div>
 const money=(v:any)=><span className={tone(v)}>{fmt(v,4)} $</span>
 const credit=Math.round(x.b[7]*2880)
 const receipts=ts.filter(v=>v.fees!=null),net=receipts.reduce((a,v)=>a+v.net,0),gross=net+d.fees
 const covered=all.filter(e=>e.phase===4), dates=new Set(covered.map(e=>e.at))
 const opening=events[0].eq-events[0].r
 const quota=timing(d,x)
 const action=<><h3>Décision #{x.s} <small>{dt(x.t).slice(11)} UTC</small></h3>
 <div className="signal"><b>{names[x.a]}</b> → {impact(x)}</div>
 {kv('Choix possibles',allowed(x))}{kv('Masquées',allowed(x,0))}{kv('ENTER',x.m[1]?'Disponible':x.b[14]?'Position ouverte':x.b[4]?'Risque':x.b[6]>=.999?'3 cycles clos':'Indisponible')}{kv('Crédits libres avant',Math.round(x.b[5]*3)+' / 3')}{(quota.exhausted||x.b[14])&&<Credits x={x} d={d}/>}{kv('Retour du pas',money(x.r))}
 {kv('Support 24 h',fmt(snap[6]))}{kv('Résistance 24 h',fmt(snap[7]))}</>
 
 const groups:Row[]=[]
 for(const e of show){
  const prev=groups[groups.length-1]
  if(filter==='Toutes'&&prev&&!e.free&&e.a===0&&!e.rej&&prev.a===0&&!prev.free&&!prev.rej&&prev.s-prev.count===e.s&&impact(prev)===impact(e)&&prev.eq===e.eq&&prev.r===0&&e.r===0&&prev.c===e.c&&allowed(prev)===allowed(e)){prev.count++;prev.begin=e.t}
  else groups.push({...e,count:1,begin:e.t})
 }
 const journal=<><div className="tools"><strong>Journal des décisions</strong><select aria-label="Filtrer les décisions" value={filter} onChange={e=>{B(e.target.value);N(100)}}>{['Toutes','Pas par pas','Libres','Imposées','ENTER bloqué','Rejets','Protections',...names].map(v=><option key={v}>{v}</option>)}</select><small>{show.length} / {events.length} pas · {d.reject} refus · {groups.length} lignes</small></div>
 <Table heads={['Pas','Date UTC','Action','Origine','Réaction','Actions masquées','Retour $','Capital $','Cycles 48h']} rows={groups.slice(0,limit).map(e=>[e.count>1?(e.s-e.count+1)+'–'+e.s:e.s,e.count>1?dt(e.begin).slice(5)+' → '+dt(e.t).slice(5):dt(e.t),names[e.a]+(e.count>1?' × '+e.count:''),e.free?'Acteur':'Imposée',impact(e),allowed(e,0),money(e.r),fmt(e.eq,4),e.c])} click={j=>inspect(groups[j],true)}/>
 {groups.length>limit&&<div className="tools"><button onClick={()=>N(limit+200)}>Afficher plus · {groups.length-limit} restantes</button></div>}<p>Les attentes imposées identiques sont regroupées. Choisissez « Pas par pas » pour les détailler. Un masque intervient avant le tirage. Il ne prouve aucune tentative d’achat. Seuls les refus enregistrés après décision sont comptés. Les probabilités individuelles avant masque ne sont pas journalisées.</p></>
 const trades=<><h3>Positions · épisode {d.ep}<small>{d.closed} sorties avec reçu</small></h3>
 <Table heads={['Cycle','Origine','Entrée UTC','Achat','SL','TP','Sortie UTC','Vente','Motif','BTC','Brut $','Frais $','Net $']} click={j=>cycle(rev[j])} rows={rev.map((v,i)=>[ts.length-i,v.source,dt(v.buy),fmt(v.entry),fmt(v.entry*.992),fmt(v.entry*1.015),dt(v.sell),fmt(v.exit),d.cut&&!v.sell?'Fin de séquence':reason[v.reason]||v.reason,fmt(v.qty,8),money(v.fees==null?undefined:v.net+v.fees),fmt(v.fees,4),money(v.net)])}/>
 <p>EX indique une position préparée avant le contrôle de l’acteur. Pour les exercices clôturés avant le premier pas PPO, le net vient du capital et le journal ne fournit pas tous les détails d’exécution. Les horaires de ces sorties sont estimés.</p></>
 return <section className={'terminal skills '+(!page&&full?'expand':'')}>
 <div className="ticker"><div className="pair"><i>₿</i> BTC/USDT <small>flow18</small></div>
 <select value={ep} aria-label="Épisode" onChange={e=>reset(+e.target.value)}><option value={0}>Suivre le modèle</option>{[...all].reverse().map(v=><option key={v.ep} value={v.ep}>#{v.ep} · {dt(v.at).slice(5)} · P{v.phase}</option>)}</select>
 <div className="activity"><strong className={error||stale?'loss':'gain'}>● {error?'Flux interrompu':idx.done?(idx.code==='0'?'Terminé':'Arrêté'):stale?'Données anciennes':'Actualisé'}</strong>　{fmt(idx.step,0)} / 500 000　·　{idx.total} clôtures avec reçu<progress value={idx.step} max={500000}/></div></div>
 <div className="key summary" data-step={d.step}><b>Épisode {d.ep} · {phases[d.phase]} · pas {d.step}</b><span>{dt(lastEvent.t)} UTC</span><span>{fmt(d.eq,4)} $　{money(d.eq-20.5)}</span><span>{d.free} choix libres / {d.n}</span><span>{d.cycles}/3 cycles sur 48 h · {d.held?'En position':'Hors position'}</span><span>{d.tier}</span>{ep!==0&&<button onClick={()=>reset()}>Reprendre le suivi ↗</button>}</div>
 <div hidden={page!==0}>
 <div className="workspace"><article className="market"><Graph d={d} focus={t} freeze={pin} pick={e=>inspect(e)} manual={!!ep} command={cmd}/>
 <div className="tools"><button onClick={()=>reset()}>Suivre</button><button onClick={()=>jump(x.t,true)}>Épisode</button><button disabled={!t} onClick={()=>t&&cycle(t)}>Cycle</button><button onClick={()=>F(!full)}>{full?'Réduire':'Agrandir'}</button><small>{ep?'Vue épinglée':'Suivi automatique'}</small></div>
 {t&&<div className="key"><b>{t.sell?'Historique':d.cut?'Fin de séquence':'Position ouverte'} · Cycle {ts.indexOf(t)+1} · {t.source}</b><span>Entrée {fmt(t.entry)}</span><span className="gain">TP {fmt(t.entry*1.015)}</span><span className="loss">SL {fmt(t.entry*.992)}</span>{money(t.net)}</div>}
 </article><aside>{action}<h3>Positions <small>Net par cycle</small></h3><div className="picks">{rev.map(v=><button key={v.buy} aria-pressed={v===t} onClick={()=>cycle(v)}><b>#{ts.indexOf(v)+1}</b><span>{dt(v.buy).slice(11)} · {v.source}</span>{money(v.net)}</button>)}</div></aside></div>
 </div>
 {page===0&&trades}
 {page===1&&<><h3>Apprentissage · 32 derniers lots globaux</h3><div className="cards"><div>Choix libres cumulés<strong>{fmt(idx.step-idx.forced,0)}</strong></div><div>Décisions imposées<strong>{fmt(100*idx.forced/idx.step,1)} %</strong></div><div>Clôtures avec reçu<strong>{idx.total}</strong></div><div>Départs distincts · phase 4<strong>{dates.size} / {covered.length}</strong></div></div><Table heads={['Pas','Phase','Choix libres','Imposés','P(ENTER) autorisé','P(EXIT) autorisé','Entropie libre','KL libre','Variance expliquée','MSE avant','MSE après','Pas/s']} rows={[...up].reverse().map(v=>[v.step,v.phase,v.choices,v.forced,fmt(v.means[1],4),fmt(v.means[3],4),fmt(v.entropy_free,4),fmt(v.kl_free,6),fmt(v.ev,4),fmt(v.mse0,6),fmt(v.mse1,6),fmt(v.rate)])}/><p>Probabilités moyennes après mise à jour sur les états où chaque action est autorisée. La variance expliquée porte sur les cibles PPO.</p></>}
 {page===2&&<><h3>Dernier lot PPO terminé · pas {u.step} <small>Collecte globale · {idx.step-u.step} pas depuis ce lot</small></h3>
 {kv('Portefeuille complet · dates de départ distinctes',dates.size+' sur '+covered.length+' épisodes')}
 {covered.length>1&&dates.size===1&&<p className="alert">Même fenêtre TRAIN répétée. Ces épisodes ne mesurent pas la généralisation.</p>}
 {kv('Acteur · choix libres sur ce lot',u.choices+' / 500')}{kv('Débit',fmt(u.rate)+' pas/s '+(u.fast?'· alerte > 20':''))}{kv('Groupes à vérifier',u.zero?.join(', ')||'Aucun signalé')}{kv('KL libre · limite 0,02',fmt(u.kl_free,7))}{kv('Arrêt de risque · épisode',d.halt?'Oui':'Non')}<Table heads={['Module','Normes de gradient cumulées','Variation des poids']} rows={Object.keys(u.module_grad||{}).map(k=>[k,u.module_grad[k].toExponential(4),u.module_delta[k].toExponential(4)])}/><p>Les modules pi appartiennent à l’acteur, vf au critic. Les lots entièrement imposés ne mettent pas à jour l’acteur.</p></>}
 {page===3&&<><h3>Épisodes · capital réinitialisé à 20,50 $</h3><Table heads={['Épisode','Départ UTC','Phase','Préparation','Pas','Choix libres','Sorties avec reçu','Capital $','Écart $']} rows={[...all].reverse().map(e=>[e.ep,dt(e.at),phases[e.phase],e.prefix,e.n,e.free,e.closed,fmt(e.eq,4),money(e.eq-20.5)])} click={j=>{reset(all[all.length-1-j].ep);location.hash='trades'}}/><h3>Checkpoints</h3><Table heads={['Pas','Modèle','SHA-256']} rows={idx.checkpoints.map((v:Row)=>[v.step,v.path,v.sha256])}/></>}
 {page===4&&<><Workflow x={x} d={d} idx={idx} paused={!!ep||error||stale} meaning={impact(x)}/><div className="gridinfo"><div>{action}</div><div><h3>Budget avant action</h3>{kv('Position engagée',x.b[14]?'Oui':'Non')}{kv('Cycles déjà clos',Math.round(x.b[6]*3))}{kv('Premier crédit renouvelé dans',quota.renew)}{kv('Exposition maximale',fmt(x.b[11]*100)+' %')}{kv('Risque du palier',fmt(x.b[12]*100)+' %')}{kv('Capital après action',fmt(x.eq,4)+' $')}</div></div></>}
 {[0,4,5].includes(page)&&journal}
 {page===6&&<><h3>Compte simulé · épisode {d.ep}</h3><div className="cards"><div>Capital de l’épisode<strong>{fmt(d.eq,4)} $</strong></div><div>Brut des reçus<strong>{money(gross)}</strong></div><div>Commissions<strong>{money(-d.fees)}</strong></div><div>Net des reçus<strong>{money(net)}</strong></div></div>
 {kv('Variation de la préparation',money(opening-20.5))}{kv('Variation sous contrôle PPO',money(d.eq-opening))}{kv('Variation depuis le reset',money(d.eq-20.5))}{kv('Drawdown du mois simulé',fmt(d.dd*100)+' %')}{kv('Position en cours',d.held?'Oui':'Non')}{trades}</>}
 {page===7&&<><h3>Paper trading désactivé</h3><p>Simulation TRAIN uniquement. Aucun ordre envoyé. Dernier événement simulé au pas {lastEvent.s} · {impact(lastEvent)}.</p>{trades}</>}
 {page===8&&<><h3>Contrat flow18 · lecture seule</h3>{kv('Marché','BTC / USDT · SPOT long')}{kv('Capital initial · ordre minimum','20,50 $ · 11 $')}{kv('TP / SL','+1,5 % / −0,8 %')}{kv('Commission / glissement par côté','0,20 % / 0,02 %')}{kv('Drawdown mensuel UTC','40 %')}{kv('Cadence cible','1 à 3 cycles sur 48 h')}{kv('Palier de cet épisode',d.tier)}{kv('Durée maximale','48 h')}{kv('Observation','5 min · 1 h · 4 h')}</>}
 <div className="key"><span>TRAIN · Simulation en lecture seule · Journal {new Date(idx.updated*1000).toISOString().slice(11,19)} UTC</span><a href="/archives-budget18.html">Ancien terminal et outils de recherche ↗</a></div>
 </section>
}

