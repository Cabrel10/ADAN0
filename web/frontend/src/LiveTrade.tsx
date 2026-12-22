import {useEffect,useState} from 'react'
import './live-trade.css'

type Values=Record<string,number>
type Frame={bars:number[][],inputs:Values,close:string}
type Fill={entered:boolean,closed:boolean,timestamp:string,entry_price:number,exit_price?:number,quantity?:number,net?:number,reason?:string,fee_delta:number}
type Snapshot={
  step:number,budget:number,updated:number,complete?:boolean,stopped:boolean,
  timestamp:string,decision_time:string,month_id:number,credits:number,tier:number,mark:number,
  equity:number,fees:number,trades:number,linked_equity:number,linked_dd:number,
  linked_max_dd:number,cumulative_fees:number,cumulative_closes:number,
  frames:Record<string,Frame>,charts:Values,curve:number[][],fills:Fill[],hmm:number[],s1:number[],
  position?:{size:number,entry:number,pnl:number,target:number,stop:number},
  choice:number,legal:boolean[],outcome:string,prob:number,
  gate?:{step:number,safety:string[],warnings:string[],critic:string}
}
const fmt=(n:number|undefined,d=2)=>n==null?'—':n.toLocaleString('fr-FR',{minimumFractionDigits:d,maximumFractionDigits:d})
const pct=(n:number)=>fmt(n*100)+' %'
const barTime=(s:string)=>s.slice(0,16).replace('T',' ')
const clock=(n:number)=>new Date(n*1000).toLocaleTimeString('fr-FR',{timeZone:'Africa/Douala'})
const directions=['Attendre','Acheter','Conserver','Vendre','Petit achat']
const events:Record<string,string>={buy:'Achat exécuté',sell:'Vente exécutée',hold:'Maintien',wait:'Attente'}
const tone=(n:number)=>n>0?'up':n<0?'down':''
const tfs=['5m','1h','4h','1d']

function Candles({frame,pos}:{frame:Frame,pos?:Snapshot['position']}){
 const [hover,set]=useState<number|null>(null)
 const bars=frame.bars, count=bars.length, w=680/count, index=hover==null?count-1:Math.min(hover,count-1)
 const [time,o,h,l,c]=bars[index], top=Math.max(...bars.map(b=>b[2])), bottom=Math.min(...bars.map(b=>b[3]))
 const range=(top-bottom)||1, y=(price:number)=>14+224*(top-price)/range
 return <div className="lt-graph">
  <div className="lt-read"><span>{new Date(time*1000).toISOString().slice(5,16).replace('T',' ')} UTC</span>
  {['O','H','B','C'].map((s,i)=><span key={s}>{s} <b className={tone(c-o)}>{fmt([o,h,l,c][i])}</b></span>)}</div>
  <svg viewBox="0 0 780 272" aria-label="Bougies closes reçues par le modèle" role="img" onPointerLeave={()=>set(null)}
    onPointerMove={e=>{const rect=e.currentTarget.getBoundingClientRect();set(Math.max(0,Math.floor((e.clientX-rect.left)*780/rect.width/w)))}}>
   {[0,1,2,3,4].map(i=><g key={i}><path d={'M0 '+(14+56*i)+'h680'} stroke="#243143"/>
    <text x="690" y={19+56*i}>{fmt(top-i*range/4)}</text></g>)}
   <rect x={index*w} y="6" width={w} height="240" fill="#94bbff15"/>
   {bars.map(([,open,high,low,close],i)=>{
     const x=(i+.5)*w,col=close>=open?'#39d7b2':'#fb7e87'
     return <g key={i}><line x1={x} x2={x} y1={y(high)} y2={y(low)} stroke={col} strokeWidth="1.5"/>
     <rect x={x-.32*w} width={w*.64} y={Math.min(y(open),y(close))} height={Math.max(1.5,Math.abs(y(close)-y(open)))} fill={col}/></g>
   })}
   {pos&&[pos.entry,pos.stop,pos.target].map((p,i)=>p>=bottom&&p<=top?<line key={i} x1="0" x2="680" y1={y(p)} y2={y(p)} stroke={['#8abaff','#fb7e87','#39d7b2'][i]} strokeDasharray="5 4"/>:null)}
   {[0,1,2,3].map(i=>{const b=bars[Math.round((count-1)*i/3)]
    return <text key={i} x={i*680/3} textAnchor={i===0?'start':i===3?'end':'middle'} y="266">{new Date(b[0]*1000).toISOString().slice(5,16).replace('T',' ')}</text>})}
  </svg>
 </div>
}
function Curve({points}:{points:number[][]}){
 if(points.length<2)return null
 const vals=points.map(p=>p[1]),min=Math.min(...vals),max=Math.max(...vals),start=points[0][0]
 const last=points[points.length-1][0]
 return <div className="lt-curve"><small>Capital chaîné · pas {fmt(start,0)} – {fmt(last,0)}</small>
 <svg viewBox="0 0 400 45" preserveAspectRatio="none" aria-label="Évolution récente du capital chaîné"><polyline fill="none" stroke="#84b6ff" strokeWidth="2" vectorEffect="non-scaling-stroke" points={points.map(([s,v])=>((s-start)*400/(last-start||1))+','+(42-(v-min)*39/(max-min||1))).join(' ')}/></svg>
 <small>{fmt(min)} – {fmt(max)} USDT</small></div>
}
function Book(){
 const [book,set]=useState<{bids:string[][],asks:string[][],time:number}|null>(null)
 const [status,state]=useState('Connexion au marché…')
 useEffect(()=>{
   let closed=false,socket:WebSocket|undefined,timer=0,watch=0
   function reconnect(){
     if(closed)return
     window.clearTimeout(watch);set(null);state('Flux indisponible · nouvel essai dans 10 s')
     timer=window.setTimeout(open,10000)
   }
   function open(){
     if(closed)return
     try{
       const ws=socket=new WebSocket('wss://data-stream.binance.vision/ws/btcusdt@depth10')
       function heartbeat(){window.clearTimeout(watch);watch=window.setTimeout(()=>ws.close(),8000)}
       heartbeat()
       ws.onmessage=event=>{
         if(closed||socket!==ws)return
         try{
           const {bids,asks}=JSON.parse(event.data)
           if(![bids,asks].every(a=>Array.isArray(a)&&a.length>0&&a.length<=10&&a.every(([p,q])=>Number(p)>0&&Number(q)>0)))throw Error()
           set({bids,asks,time:Date.now()/1000});heartbeat()
         }catch{ws.close()}
       }
       ws.onclose=reconnect;ws.onerror=()=>ws.close()
     }catch{reconnect()}
   }
   open()
   return ()=>{closed=true;window.clearTimeout(timer);window.clearTimeout(watch);socket?.close()}
 },[])
 return <div><p>Binance Spot · BTC/USDT actuel · extérieur à la simulation historique. ADAN ne reçoit aucune de ces cotations.</p>
 {book?<><div className="lt-grid2">{[book.bids,book.asks].map((side,i)=><div key={i}>
 <div className="lt-line"><span>{i?'Ventes':'Achats'} · USDT</span><span>BTC</span></div>
 {side.map(([price,size])=><div key={price} className="lt-line"><b className={i?'down':'up'}>{fmt(+price)}</b><span>{fmt(+size,6)}</span></div>)}</div>)}</div>
 <small>Reçu à {clock(book.time)} · Douala</small></>:<p role="status">{status}</p>}</div>
}
function Inputs({d,tf}:{d:Snapshot,tf:string}){
 const [section,choose]=useState(0),[q,search]=useState('')
 const chart=Object.entries(d.charts)
 const lists=[Object.entries(d.frames[tf].inputs),chart.filter(([k])=>k.startsWith(tf+'_')),
  chart.filter(([k])=>!tfs.some(t=>k.startsWith(t+'_'))),chart]
 const data=lists[section].filter(([k])=>k.toLowerCase().includes(q.trim().toLowerCase()))
 return <section className="lt-box">
 <h3>Indicateurs reçus par l’acteur</h3>
 <p>Dernière bougie close • valeurs fournies au réseau après transformation. Leur présence ne mesure pas leur influence.</p>
 <div className="lt-tabs">{['Canaux '+tf,'Structure '+tf,'Intervalles croisés','Tout le graphique'].map((s,i)=>
 <button key={i} aria-pressed={i===section} onClick={()=>choose(i)}>{s} · {lists[i].length}</button>)}</div>
 <input type="search" aria-label="Filtrer les indicateurs" value={q} onChange={e=>search(e.target.value)} placeholder="Rechercher RSI, support, fib, bb…"/>
 <div className="lt-values">{data.map(([k,v])=><div key={k} className="lt-line"><span>{k}</span><b title={String(v)}>{fmt(v,5)}</b></div>)}
 {!data.length&&<p>Aucune correspondance dans ce groupe.</p>}</div>
 <details><summary>Contexte HMM et scores System One</summary>
 {[...d.hmm,...d.s1].map((v,i)=><div className="lt-line" key={i}><span>{i<3?'HMM '+(i+1):'System One '+(i-2)}</span><b>{fmt(v,5)}</b></div>)}</details>
 </section>
}

function Orders({d}:{d:Snapshot}){
 const [depth,tab]=useState(false)
 return <section className="lt-box"><h3>Carnet d’ordres</h3>
 <div className="lt-tabs"><button aria-pressed={!depth} onClick={()=>tab(false)}>Ordres simulés</button>
 <button aria-pressed={depth} onClick={()=>tab(true)}>Marché actuel ↗</button></div>
 {depth?<Book/>:<><p>Exécutions depuis la reprise · heures UTC. Les bougies historiques ne contiennent aucun carnet de marché.</p>
 {d.position&&<div className="lt-line"><span>Sorties conditionnelles</span><b className="down">SL {fmt(d.position.stop)}</b><b className="up">TP {fmt(d.position.target)}</b></div>}
 <div className="lt-scroll"><table><thead><tr><th>Barre</th><th>Sens</th><th>Prix</th><th>Frais</th><th>Net cycle</th></tr></thead>
 <tbody>{d.fills.map((f,i)=><tr key={i}><td>{barTime(f.timestamp).slice(5)}</td>
 <td className={f.closed?'down':'up'}>{f.entered&&f.closed?'Aller-retour':f.closed?'Vente':'Achat'}<small>{f.reason}</small></td>
 <td>{fmt(f.exit_price??f.entry_price)}</td><td>{fmt(f.fee_delta,4)}</td><td className={tone(f.net??0)}>{fmt(f.net,4)}</td></tr>)}</tbody></table>
 {!d.fills.length&&<p>Aucune exécution observée depuis la reprise.</p>}</div></>}
 </section>
}
export default function LiveTrade(){
 const [d,show]=useState<Snapshot|null>(null),[tf,select]=useState('5m')
 const [error,fail]=useState(false),[now,tick]=useState(Date.now()/1000)
 useEffect(()=>{
  let gone=false,timer=0
  const controller=new AbortController()
  async function poll(){
   try{
    const res=await fetch('/adan-training.json?t='+Date.now(),{cache:'no-store',signal:controller.signal})
    if(!res.ok)throw Error()
    const s=await res.json()
    if(!Number.isFinite(s.step)||!s.charts||!tfs.every(t=>s.frames?.[t]?.bars?.length))throw Error()
    if(!gone){show(s);fail(false)}
   }catch{if(!gone)fail(true)}
   finally{if(!gone)timer=window.setTimeout(poll,2000)}
  }
  poll()
  const heartbeat=window.setInterval(()=>tick(Date.now()/1000),2000)
  return ()=>{gone=true;window.clearInterval(heartbeat);window.clearTimeout(timer);controller.abort()}
 },[])
 if(!d)return <div className="lt"><section className="lt-box"><h2>BTC / USDT · PPO D5c</h2>
 <p role="status">{error?'Données indisponibles. Nouvelle tentative automatique…':'Chargement du dernier état simulé…'}</p></section></div>
 const pos=d.position,frame=d.frames[tf],lag=now-d.updated
 const status=d.stopped?'Arrêt contrôlé':d.complete?'Terminé':error?'Connexion interrompue':lag>45||lag< -45?'Dernier état connu':'Flux récent'
 return <div className="lt">
 <div className="lt-head"><h2>BTC <span>/ USDT</span></h2><span className="lt-tag">PPO D5c · TRAIN</span>
 <span className={status==='Flux récent'?'up':'warn'}>● {status}</span><small>{clock(d.updated)} Douala</small>
 <strong>{fmt(d.step,0)} <small>/ {fmt(d.budget,0)} pas · {pct(d.step/d.budget)}</small></strong></div>
 <div className="lt-progress"><div style={{width:(100*d.step/d.budget)+'%'}}/></div>
 <div className="lt-stats">
 <div>Capital chaîné <b className={tone(d.linked_equity-20.5)}>{fmt(d.linked_equity,4)}</b><small>{pct(d.linked_equity/20.5-1)} depuis 20,50</small></div>
 <div>Équité du mois <b>{fmt(d.equity,4)}</b><small>Segment {d.month_id+1} · {d.timestamp.slice(0,7)}</small></div>
 <div>Repli chaîné depuis le pic <b className={d.linked_dd>=.20?'warn':''}>{pct(d.linked_dd)}</b><small>Max. chaîné {pct(d.linked_max_dd)}</small></div>
 <div>Frais cumulés (tous segments) <b>{fmt(d.cumulative_fees,4)}</b><small>{d.cumulative_closes} cycles clos cumulés</small></div>
 <div>Crédits sur 48 h <b>{d.credits} / 3</b><small>Palier {d.tier+1} sur 5</small></div>
 </div>
 <div className="lt-layout">
 <section className="lt-box">
 <div className="lt-head"><h3>Vue du modèle</h3><div className="lt-tabs">{tfs.map(t=>
 <button key={t} aria-pressed={tf===t} onClick={()=>select(t)}>{t}</button>)}</div></div>
 <p>{frame.bars.length} bougies • clôture au {barTime(frame.close)} UTC</p>
 <Candles frame={frame} pos={pos}/><Curve points={d.curve}/>
 </section>
 <section className="lt-box">
 <div className="lt-head"><h3>{pos?'Position longue':'Sans position'}</h3><small>Simulation · USDT</small></div>
 <p>Décision du {barTime(d.decision_time)} UTC</p>
 <div className="lt-action"><b>{directions[d.choice]}</b><span>{pct(d.prob)} au tirage</span></div>
 <div className="lt-line"><span>Exécution</span><b>{events[d.outcome]??d.outcome}</b></div>
 <div className="lt-line"><span>Prix après la barre</span><b>{fmt(d.mark)}</b></div>
 {pos&&<><div className="lt-line"><span>Entrée · {fmt(pos.size,7)} BTC</span><b>{fmt(pos.entry)}</b></div>
 <div className="lt-line"><span>Latent après frais d’entrée</span><b className={tone(pos.pnl)}>{fmt(pos.pnl,4)}</b></div>
 <div className="lt-line"><span>Stop / objectif</span><b>{fmt(pos.stop)} / {fmt(pos.target)}</b></div></>}
 <p>Actions autorisées avant la décision</p>
 <div className="lt-head">{d.legal.map((ok,i)=>ok?<span key={i} className="lt-tag">{directions[i]}</span>:null)}</div>
 <p>Plancher chaîné de 16,40 USDT contrôlé tous les 1 000 pas.</p>
 {d.gate&&<small>Checkpoint {fmt(d.gate.step,0)} · critique {d.gate.critic}
 {d.gate.safety.length>0&&<div className="down">{d.gate.safety.join(' · ')}</div>}
 {d.gate.warnings.map(w=><div className="warn" key={w}>{w==='peak drawdown 20 pct'?'Repli de 20 % atteint dans la fenêtre':w==='critic failure and drawdown'?'Critique instable et repli':w}</div>)}</small>}
 </section>
 <Inputs d={d} tf={tf}/><Orders d={d}/>
 </div>
 </div>
}
