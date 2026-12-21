import {useEffect,useRef,useState} from 'react'
import {createChart,CrosshairMode,LineStyle,UTCTimestamp,SeriesMarker} from 'lightweight-charts'

type Trade={id:number,buy:number,entry:number,reason:string,sell?:number,exit?:number,qty?:number,net?:number,fees?:number}
type Snapshot={ep:number,step:number,bars:number[][],eq:number,dd:number,forced:number,decisions:number,tier:string,trades:Trade[],recent:number,at:number,halted:boolean}
type Index={episodes:[number,number,number][],step:number,total:number,updated:number,done:boolean,code:string|null}
const fmt=(n?:number,d=2)=>n==null?'—':n.toLocaleString('fr-FR',{minimumFractionDigits:d,maximumFractionDigits:d})
const date=(t?:number)=>t?new Date(t*1000).toISOString().slice(5,16).replace('T',' · '):'—'
const reason:Record<string,string>={AGENT_CLOSE:'Sortie ADAN',take_profit:'Objectif atteint',stop_loss:'Stop déclenché',open:'En position',cut:'Fin de séquence',max_duration:'Expiration'}
const path='/assets/adan-budget18/'
async function read<T>(file:string,signal:AbortSignal):Promise<T>{
 const r=await fetch(path+file+'.json',{cache:'no-store',signal})
 if(!r.ok)throw Error(String(r.status))
 return r.json()
}
const green='#25c6a5',red='#f45c70'
function Chart({data,focus,mode,pick,interval,ema}:{interval:number,ema:boolean,data:Snapshot,focus?:Trade,mode:string,pick:(id:number)=>void}){
 const bucket=(t:number)=>Math.floor(t/interval)*interval
 const node=useRef<HTMLDivElement>(null),legend=useRef<HTMLDivElement>(null)
 const pickRef=useRef(pick);pickRef.current=pick
 const key=useRef(''),manual=useRef(false),[resize,R]=useState(0)
 const [chart]=useState(()=>({ma:null as any,c:null as any,s:null as any,lines:[] as any[],trades:[] as Trade[]}))
 useEffect(()=>{
 const c=chart.c=createChart(node.current!,{autoSize:true,layout:{background:{color:'#10141d'},textColor:'#94a8c1'},grid:{vertLines:{color:'#1c222e'},horzLines:{color:'#1c222e'}},rightPriceScale:{borderVisible:false,scaleMargins:{top:.18,bottom:.18}},timeScale:{timeVisible:true,secondsVisible:false,borderVisible:false},crosshair:{mode:CrosshairMode.Normal},localization:{locale:'fr-FR'}})
 const s=chart.s=c.addCandlestickSeries({upColor:green,downColor:red,wickUpColor:green,wickDownColor:red,borderVisible:false})
 chart.ma=c.addLineSeries({color:'#eeb35b',lineWidth:1,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false})
 c.subscribeCrosshairMove(e=>{const v=e.seriesData.get(s) as any;if(legend.current)legend.current.textContent=v?date(Number(e.time))+' UTC   O '+fmt(v.open)+'   H '+fmt(v.high)+'   B '+fmt(v.low)+'   C '+fmt(v.close):'Survolez une bougie pour lire les prix'})
 c.subscribeClick(e=>{const t=chart.trades.find(v=>bucket(v.buy)===e.time||(v.sell&&bucket(v.sell)===e.time));if(t)pickRef.current(t.id)})
 const el=node.current!
 const observer=new ResizeObserver(()=>{R(k=>k+1)})
 observer.observe(el)
 const drag=()=>{manual.current=true}
 el.addEventListener('wheel',drag)
 el.addEventListener('pointermove',move)
 function move(e:PointerEvent){if(e.buttons)drag()}
 return ()=>{observer.disconnect();el.removeEventListener('wheel',drag);el.removeEventListener('pointermove',move);c.remove();chart.lines=[];key.current=''}
 },[])
 useEffect(()=>{
 const {s,c}=chart
 const next=[data.ep,mode,mode==='trade'?focus?.id:0,resize].join('/')
 const keep=next===key.current && (manual.current || (mode==='trade'&&focus?.sell))
 const previous=keep?c.timeScale().getVisibleLogicalRange():null
 if(key.current!==next)manual.current=false
 key.current=next
 chart.trades=mode==="trade"&&focus?[focus]:data.trades
 const bars:{time:number,open:number,high:number,low:number,close:number}[]=[]
 for(const [stamp,open,high,low,close] of data.bars){
 const time=bucket(stamp),b=bars[bars.length-1]
 if(!b||time!==b.time)bars.push({time,open,high,low,close})
 else{b.close=close;b.high=Math.max(high,b.high);b.low=Math.min(low,b.low)}
 }
 s.setData(bars)
 let avg=bars[0].close
 chart.ma.setData(ema?bars.map(b=>({time:b.time,value:avg+=(b.close-avg)*2/21})).slice(19):[])
 
 const markers:SeriesMarker<UTCTimestamp>[]=[]
 for(const [i,t] of data.trades.entries()){
 const sel=t.id===focus?.id
 if(mode==='trade'&&!sel)continue
 markers.push({time:bucket(t.buy) as UTCTimestamp,position:'belowBar',shape:'arrowUp',color:green,text:mode==='trade'?'E':'',size:mode==='trade'?1.5:0.6})
 if(t.sell)markers.push({time:bucket(t.sell) as UTCTimestamp,position:'aboveBar',shape:'arrowDown',color:red,text:mode==='trade'?'S':'',size:mode==='trade'?1.5:0.6})
 }
 s.setMarkers(markers)
 for(const l of chart.lines)s.removePriceLine(l)
 chart.lines=[]
 if(focus&&mode==='trade'){
 for(const [price,color,title] of [[focus.entry,green,'Entrée'],[focus.exit,red,'Sortie']] as const)if(price)chart.lines.push(s.createPriceLine({price,color,title,lineWidth:1,lineStyle:LineStyle.Dashed,axisLabelVisible:true}))
 const from=(bucket(focus.buy)-bars[0].time)/interval
 const to=(bucket(focus.sell??data.at)-bars[0].time)/interval
 const margin=Math.min(node.current!.clientWidth<560?9:24,Math.max(3,Math.floor(bars.length/3)))
 c.timeScale().setVisibleLogicalRange(previous??{from:from-margin,to:Math.max(from,to)+margin})
 }else if(previous)c.timeScale().setVisibleLogicalRange(previous)
 else if(mode==='all')c.timeScale().fitContent()
 else c.timeScale().setVisibleLogicalRange({from:Math.max(-1,bars.length-(node.current!.clientWidth<560?35:105)),to:bars.length+4})
 },[data,focus,mode,resize,ema])
 function scale(factor:number){
 const ts=chart.c.timeScale(),r=ts.getVisibleLogicalRange()
 if(!r)return
 manual.current=true
 const mid=(r.from+r.to)/2,half=Math.max(3,(r.to-r.from)*factor/2)
 ts.setVisibleLogicalRange({from:mid-half,to:mid+half})
 }
 return <><div className="magnify"><button aria-label="Dézoomer" onClick={()=>scale(1.5)}>−</button><button aria-label="Zoomer" onClick={()=>scale(0.66)}>+</button></div><div ref={legend} className="readout">Survolez une bougie pour lire les prix</div><div className="plot" ref={node}/></>
}
export default function Monitor(){
 const [interval,B]=useState(300),[ema,A]=useState(false),[full,F]=useState(false)
 useEffect(()=>{function escape(e:KeyboardEvent){if(e.key==='Escape')F(false)}window.addEventListener('keydown',escape);return ()=>window.removeEventListener('keydown',escape)},[])
 const [zoom,Z]=useState(0)
 const [idx,I]=useState<Index>(),[data,D]=useState<Snapshot>(),[episode,E]=useState(0),[selection,S]=useState(0),[err,X]=useState(false),[mode,M]=useState('trade')
 useEffect(()=>{
 let timer=0,last=-1
 const controller=new AbortController()
 async function refresh(){
 try{
 const i=await read<Index>('index',controller.signal)
 const id=episode||i.episodes.length
 if(last!==i.step){
 const d=await read<Snapshot>('e'+id,controller.signal)
 if(d.ep!==id||controller.signal.aborted)return
 D(old=>old?.step===d.step && old.ep===d.ep?old:d);last=i.step
 }
 I(i);X(false)
 }catch{if(!controller.signal.aborted)X(true)}
 finally{if(!controller.signal.aborted)timer=window.setTimeout(refresh,6000)}
 }
 refresh();return ()=>{controller.abort();clearTimeout(timer)}
 },[episode])
 if(!data||!idx)return <p role="status">{err?'Journal indisponible · nouvel essai automatique':'Lecture du journal PPO…'}</p>
 const trades=data.trades,t=trades.find(v=>v.id===selection)??trades[trades.length-1]
 const pick=(id:number)=>{S(id);M('trade');E(data.ep);Z(j=>j+1);if(innerWidth<900)window.scrollTo({top:0,behavior:'smooth'})}
 const stale=Date.now()/1000-idx.updated>120
 const state=err?'Connexion perdue':idx.done?(idx.code==='0'?'Terminé':'Arrêté'):stale?'Données anciennes':'Actualisé'
 const closed=trades.filter(v=>v.sell),pnl=data.eq-20.5
 const tone=(v?:number)=>v==null?'':v>=0?'gain':'loss'
 return <section className={'terminal '+(full?'expand':'')}>
 <div className="ticker"><div className="pair"><i>₿</i>BTC/USDT <small>SPOT</small></div>
 <select aria-label="Épisode" value={episode} onChange={e=>{E(+e.target.value);S(0);M('trade')}}><option value={0}>Suivre le modèle</option>{idx.episodes.slice().reverse().map(([id,ts,n])=><option key={id} value={id}>#{id} · {date(ts)} · {n} cycles</option>)}</select>
 <div className="activity"><strong className={err||stale||idx.done?'':'gain'}>● {state}</strong>　{fmt(idx.step,0)} / 500 000　·　{idx.total} cycles cumulés<progress value={idx.step} max={500000}/></div></div>
 <div className="workspace"><article className="market">
 <div className="tools">{[300,900,3600,14400].map((i,j)=><button key={i} aria-pressed={interval===i} onClick={()=>B(i)}>{['5m','15m','1h','4h'][j]}</button>)}<button aria-pressed={ema} onClick={()=>A(!ema)}>EMA 20</button>
 <button className="wide" onClick={()=>F(!full)} aria-label="Agrandir le graphique">{full?'Réduire':'⛶'}</button></div>
 <div className="stamp">{mode==="trade"&&t?"Entrée":"Dernier pas"} · {new Date((mode==="trade"&&t?t.buy:data.at)*1000).toISOString().slice(0,16).replace('T',' ')} UTC · Ép. {data.ep}</div>
 <Chart key={interval+'-'+zoom} interval={interval} ema={ema} data={data} focus={t} mode={mode} pick={pick}/>
 <div className="tools">{[['trade','Cycle'],['all','Épisode'],['now','Récent']].map(([key,label])=><button key={key} aria-pressed={mode===key} onClick={()=>{M(key);Z(v=>v+1)}}>{label}</button>)}<small className="wide"><span className="gain">▲ Achat</span>　<span className="loss">▼ Vente</span></small></div>
 </article>
 <aside><h3>Portefeuille <small>Ép. {data.ep}</small></h3>
 <div className="balance">{fmt(data.eq,4)} $ <small className={tone(pnl)}>{pnl>0?'+':''}{fmt(pnl,4)} $</small></div>
 <div className="kv">Cycles sur 48 h <b>{data.recent} / 3</b></div>
 <div className="kv">Repli de l’épisode <b>{fmt(data.dd*100)} %</b></div>
 <div className="kv">Choix libres <b>{data.decisions-data.forced} / {data.decisions}</b></div>
 <div className="kv">Frais des cycles clos <b>{fmt(closed.reduce((a,x)=>a+(x.fees??0),0),4)} $</b></div>
 <h3>Transactions <small>{closed.length} clôturées</small></h3>
 <div className="picks">{trades.slice().reverse().map((a,i)=><button key={a.id} aria-pressed={a===t} onClick={()=>pick(a.id)}><b>#{trades.length-i}</b><span>{date(a.buy)}</span><strong className={tone(a.net)}>{fmt(a.net,4)}</strong></button>)}
 {!t&&<p>Aucune entrée dans cet épisode.</p>}</div></aside></div>
 {t&&<div className="ticket"><b>#{trades.indexOf(t)+1}　{reason[t.reason]||t.reason}</b><span>Décision {date(t.buy-300)}</span><span className="gain">▲ {date(t.buy).slice(-5)}　{fmt(t.entry)} $</span><span className="loss">▼ {date(t.sell).slice(-5)}　{fmt(t.exit)} $</span><b className={tone(t.net)}>Net　{fmt(t.net,4)} $</b></div>}
 <h3>Journal · {data.tier} {data.halted?'· Arrêt de risque':''}<small>TRAIN　/　budget18</small></h3>
 <div className="ledger"><table><thead><tr>{['Cycle','Entrée UTC','Prix d’achat','Sortie UTC','Prix de vente','Motif','Quantité BTC','Frais $','Net $'].map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>
 {trades.slice().reverse().map((v,i)=><tr key={v.id} aria-selected={v===t} onClick={()=>pick(v.id)}><td><button >#{trades.length-i}</button></td><td>{date(v.buy)}</td><td style={{color:green}}>{fmt(v.entry)}</td><td>{date(v.sell)}</td><td>{fmt(v.exit)}</td><td>{reason[v.reason]||v.reason}</td><td>{fmt(v.qty,8)}</td><td>{fmt(v.fees,4)}</td><td style={{color:v.net==null?'inherit':v.net>=0?green:red}}>{fmt(v.net,4)}</td></tr>)}</tbody></table>
 {!trades.length&&<p>Aucune entrée dans cet épisode.</p>}</div>
 <p>E et S indiquent les exécutions. La vue Cycle isole une transaction. Choisissez une ligne pour centrer les bougies. Horaires d’ouverture des bougies d’exécution. Prix après glissement. Capital réinitialisé à 20,50 $ par épisode. Les 36 bougies précédentes servent de contexte. Les agrégations aux limites peuvent être partielles.</p>
 </section>
}
