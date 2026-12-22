import {useState,useRef,useMemo} from 'react'
type Node={id:string,x:number,y:number,label:string,sub:string,c:string,ms?:number}
type Edge={a:string,b:string,path:string,back:boolean}
const colors:Record<string,string>={mint:'#44dfc5',amber:'#ffc264',red:'#ff778d',base:'#83baff',learn:'#bd9bff',off:'#8799af'}
const fmt=(n:number,k=2)=>Number.isFinite(n)?n.toFixed(k).replace('.',','):'—'
export default function Pipeline({x,f,u,labels,state,meaning,credits,stop,select,h,trail}:any){
 const [side,S]=useState(''),[focus,F]=useState(''),[zoom,Z]=useState(1)
 const box=useRef<HTMLDivElement>(null)
 const nodes:Node[]=[],edges:Edge[]=[]
 const W=side?134:154,H=56
 const add=(id:string,x:number,y:number,label:string,sub:string,c='base',ms?:number)=>nodes.push({id,x,y,label,sub,c,ms})
 const get=(id:string)=>nodes.find(n=>n.id===id)!
 function edge(a:string,b:string,path='',back=false){
  const p=get(a),q=get(b),mid=(p.x+W+q.x)/2
  edges.push({a,b,path:path||'M'+(p.x+W)+' '+p.y+' C'+mid+' '+p.y+' '+mid+' '+q.y+' '+(q.x-3)+' '+q.y,back})
 }
 function group(prefix:string){
  const ids=Object.keys(labels).map(k=>prefix+'_'+k)
  const v=ids.reduce((t,k)=>t+(f[k]?.[1]||0),0)
  const c=ids.map(k=>state(k)[0])
  add(prefix,376,prefix==='pi'?92:233,prefix==='pi'?'Acteur  ↗':'Critic  ↗',fmt(v)+' ms · 16 modules',c.includes('red')?'red':c.includes('amber')?'amber':'mint',v)
 }
 function change(s:string){choose("");S(s);F('');Z(1);if(box.current)box.current.scrollLeft=0; if(s)select(s+'_cross_attention')}
 if(!side){
  add('market',16,92,'Bougies closes','5 min   /   1 h   /   4 h')
  add('ctx',16,233,'Contexte & S1','Plan · portefeuille')
  add('obs',195,163,'Observation','État + mémoire')
  group('pi');group('vf')
  add('risk',376,345,'Risque & crédits',credits+' / 3 disponibles',credits?'base':'amber')
  add('mask',568,92,'Masque légal',x.free?'Choix libre':'Action imposée',x.free?'mint':'amber')
  add('act',754,92,['WAIT','ENTER','HOLD','EXIT'][x.a],x.attempt?'Tentative envoyée':'Aucune tentative',x.rej?'red':h!=null&&h<.1?'amber':'mint')
  add('env',942,92,'Environnement',fmt(f.env_ms)+' ms',x.rej?'red':'mint',f.env_ms)
  add('ret',942,233,'Récompense',fmt(x.r,5)+' $',x.r<0?'red':'mint')
  add('value',568,233,'Valeur V(s)',fmt(f.value,5),'learn')
  add('gae',754,233,'Avantage GAE','Retour + bootstrap','learn')
  add('ppo',754,345,'Mise à jour PPO',u.step?'Lot global '+u.step:'Collecte en cours','learn')
  edge('market','obs');edge('ctx','obs');edge('obs','pi');edge('obs','vf');edge('pi','mask');edge('mask','act');edge('act','env')
  edge('risk','mask','M530 345 H549 V147 Q549 133 563 133 H645 V123')
  edge('env','ret','M1019 120 V140 H946 V186 H1019 V202')
  edge('vf','value');edge('value','gae');edge('ret','gae','M942 233 H911');edge('gae','ppo','M831 261 V314')
  edge('ppo','vf','M754 345 H707 Q694 345 694 332 V303 H453 V264',true)
  edge('ppo','pi','M754 358 H739 V14 H453 V61',true)
  edge('env','obs','M1019 64 V32 H272 V132',true)
 }else{
  function block(id:string,a:number,b:number){const k=side+'_'+id;add(id,a,b,labels[id],fmt(f[k]?.[1],3)+' ms',state(k)[0],f[k]?.[1])}
  add('bars',12,118,'Bougies','5m · 1h · 4h')
  block('temporal_cnn',175,46);block('temporal_lstm',335,46);block('5m',335,120)
  add('mean',498,82,'Moyenne','LSTM + 5 min')
  block('1h',335,195);block('4h',335,270)
  block('cross_attention',498,195);block('film_layer',663,195)
  add('ctx',12,342,'État global','Contexte · S1 · solde')
  block('portfolio_proj',335,345);block('context_proj',335,420);block('s1_proj',335,495)
  add('plan',498,538,'Plan & mémoire','État · filtres · entrée')
  block('fusion',663,380);block('forward_predictor',827,490)
  block('budget_project',663,45);block('level_project',827,120)
  add('sum',827,260,'Addition','Fusion + 2 branches')
  block('mlp',990,260);block('head',990,380)
  add('out',990,490,side==='pi'?'Vers le masque':'Vers le GAE',side==='pi'?'4 logits':'V(s)  '+fmt(f.value,4),'learn')
  edge('bars','temporal_cnn');edge('temporal_cnn','temporal_lstm');edge('bars','5m');edge('bars','1h');edge('bars','4h')
  edge('temporal_lstm','mean');edge('5m','mean')
  edge('mean','cross_attention','M565 110 V164');edge('1h','cross_attention');edge('4h','cross_attention')
  edge('cross_attention','film_layer')
  edge('ctx','film_layer','M146 342 H160 V308 H700 V226')
  for(const k of ['portfolio_proj','context_proj','s1_proj']){edge('ctx',k);edge(k,'fusion')}
  edge('plan','fusion','M632 538 H648 V406 H660')
  edge('film_layer','fusion','M730 223 V349')
  edge('fusion','forward_predictor');edge('fusion','sum')
  edge('budget_project','sum','M797 45 H975 V206 H931 V229')
  edge('level_project','sum','M894 148 V229')
  edge('sum','mlp');edge('mlp','head','M1057 288 V349');edge('head','out','M1057 408 V459')
 }
 const lit=(id:string)=>!focus||focus===id||edges.some(e=>e.a===focus&&e.b===id||e.b===focus&&e.a===id)
 const name=(id:string)=>get(id).label
 function pick(id:string){choose("");if(id==='pi'||id==='vf')return change(id);F(focus===id?'':id);if(side&&labels[id])select(side+'_'+id)}
 const [chosen,choose]=useState(''),[visible,V]=useState(true)
 const trace=(flow:any)=>{
  const starts:Record<string,number>={},ends:Record<string,number>={}
  let t=0
  for(const k of Object.keys(flow||{})){
   if(!/^(pi|vf)_/.test(k))continue
   const [gap,ms]=flow[k]
   starts[k]=t+gap;ends[k]=starts[k]+ms;t=ends[k]
  }
  return {starts,ends,flow,ok:Object.keys(ends).length===32}
 }
 const frames=trail.map((row:any)=>trace(row.flow))
 function measure(a:string,b:string,r:any){
  const from=side+'_'+a,to=side+'_'+b
  if(side&&r.ok&&r.ends[from]!=null&&r.starts[to]>=r.ends[from])return {ms:r.starts[to]-r.ends[from],kind:'Intervalle entre appels'}
  if(!side&&a==='obs'&&r.ok)return {ms:r.starts[b+'_temporal_cnn'],kind:'Depuis le début de l’inférence'}
  if(!side&&b==='env')return {ms:r.flow?.env_ms,kind:'Calcul du destinataire'}
  if(side&&r.flow?.[to])return {ms:r.flow[to][1],kind:'Calcul du destinataire'}
  return {ms:undefined,kind:'Sens du flux · délai inconnu'}
 }
 const info=edges.map(e=>{
  const values=frames.map((r:any)=>measure(e.a,e.b,r))
  const {ms,kind}=values.at(-1)
  const vals=values.map((v:any)=>v.ms).filter(Number.isFinite)
  const sorted=[...vals].sort((a,b)=>a-b)
  const pct=(q:number)=>sorted[Math.max(0,Math.ceil(q*sorted.length)-1)]
  const level=ms==null?0:ms<.1?3:ms<1?2:1
  const color=['#8094ad','#ffba67','#81bcff','#4de5c4'][level]
  return {...e,id:e.a+'-'+e.b,ms,kind,vals,level,color,median:pct(.5),high:pct(.95)}
 })
 const current=info.find(e=>e.id===chosen)
 const duration=(n:number)=>!Number.isFinite(n)?'—':n<1?fmt(n*1000,1)+' µs':fmt(n,2)+' ms'
 function link(id:string){choose(id===chosen?'':id);F('')}
 const text=(e:typeof info[number])=>name(e.a)+' → '+name(e.b)+' · '+e.kind+' · '+duration(e.ms)
 const positions:Record<string,number>={
  'env-obs':.32,'ppo-pi':.26,'ppo-vf':.61,'env-ret':.44,'ctx-film_layer':.39,'4h-cross_attention':.36,'risk-mask':.26,'bars-1h':.79,'bars-4h':.71,'bars-5m':.73,'ctx-portfolio_proj':.77,'ctx-context_proj':.73,'ctx-s1_proj':.75,'budget_project-sum':.28,'plan-fusion':.24
 }
 function marker(e:typeof info[number]){
  const line=document.createElementNS('http://www.w3.org/2000/svg','path')
  line.setAttribute('d',e.path)
  const length=line.getTotalLength(),pt=line.getPointAtLength(length*(positions[e.id]??.46));return {x:pt.x,y:pt.y,length}
 }
 const marks=useMemo(()=>Object.fromEntries(info.map(e=>[e.id,marker(e)])),[side])

 const total=f.inference+f.env_ms
 const pieces=!side&&Number.isFinite(total)?[
  ['Acteur',get('pi').ms!,colors.base],['Critic',get('vf').ms!,colors.learn],
  ['Autres calculs réseau',Math.max(0,f.inference-get('pi').ms!-get('vf').ms!),colors.off],
  ['Environnement',f.env_ms,colors.mint]
 ] as [string,number,string][]:[]
 const width=1140,height=side?580:405
 return <div className="pipe">
 <div className="pnav">{[['','Vue globale'],['pi','Acteur · 16'],['vf','Critic · 16']].map(([id,l])=><button key={id} aria-pressed={side===id} onClick={()=>change(id)}>{l}</button>)}<span/><button onClick={()=>Z(.5)}>Tout voir</button><button aria-label="Réduire le graphe" onClick={()=>Z(Math.max(.75,zoom-.25))}>−</button><button onClick={()=>Z(1)}>{zoom<=.5?'Ajusté':Math.round(zoom*100)+' %'}</button><button aria-label="Agrandir le graphe" onClick={()=>Z(Math.min(2,zoom+.25))}>+</button></div>
 <div className="speedKey"><button aria-pressed={visible} onClick={()=>V(!visible)}>Repères {visible?'✓':'+'}</button><span><b>▮▮▮</b> &lt; 0,1 ms</span><span><b>▮▮</b> 0,1 à &lt; 1 ms</span><span><b>▮</b> ≥ 1 ms</span><span>○ Sens seul · vitesse illustrative</span><span>Cadre pointillé · calcul seul</span></div>
 <div className="pbox" ref={box}>
 <svg viewBox={'0 0 '+width+' '+height} style={{width:zoom<=.5?100:zoom*100+'%',minWidth:zoom<=.5?0:zoom*940}} aria-label="Chemins des données ADAN">
 <defs>{Object.entries(colors).map(([id,c])=><marker key={id} id={'tip'+id} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill={c}/></marker>)}</defs>
 {info.map(e=>{
 const {a,b,path,back,color,level,id}=e
 const match=chosen===id,active=chosen?match:!focus||a===focus||b===focus
 const mode=back?(a==='env'?'base':'learn'):get(b).c
 const stroke=match?'#fff':visible&&level?color:colors[mode]
 return <g key={id} opacity={active?1:.15} className="wire" role="button" aria-label={text(e)} tabIndex={0} aria-pressed={match} onClick={()=>link(id)} onKeyDown={ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();link(id)}}}><title>{text(e)}</title>
 <path d={path} stroke="transparent" fill="none" strokeWidth={14}/>
 <path className="line" d={path} stroke={stroke} strokeOpacity={match?1:.76} strokeWidth={match?2.6:1.6} strokeDasharray={back?'6 5':undefined} fill="none" markerEnd={'url(#tip'+(visible&&level?['off','amber','base','mint'][level]:mode)+')'}/>
 </g>})}
 {visible&&info.map(e=>{
 const {id,level,color}=e,pt=marks[id]
 const active=chosen?chosen===id:!focus||e.a===focus||e.b===focus
 return <g key={id} className="badgeLink" aria-hidden="true" opacity={active?1:.12} transform={'translate('+pt.x+' '+pt.y+')'} onClick={()=>link(id)}><title>{text(e)}</title>
 {level?<><rect x="-8" y="-7" width="16" height="14" rx="4" fill="#081321" stroke={color} strokeWidth=".8" strokeDasharray={e.kind.startsWith('Calcul')?'2 2':undefined}/>{[-4,0,4].map((x,i)=><rect key={i} x={x-1.2} y="-3.5" width="2.4" height="7" rx="1" fill={i<level?color:'#304157'}/>)}</>:<circle r="3.6" stroke="#91a5bc" strokeWidth="1.4" fill="#081321"/>}</g>})}
 <g className="pulseLayer" aria-hidden="true" pointerEvents="none">
 {info.map(({a,b,id,path,level,color,back})=>{
 const length=marks[id].length, count=Math.min(5,Math.max(1,Math.ceil(length/158)))
 const seconds=Math.max(.92,length/[68,45,78,122][level])
 const bright=chosen?chosen===id:!focus||a===focus||b===focus
 const tint=level?color:back&&a==='ppo'?'#d9baff':'#b3dbff'
 return <g key={side+id} data-wire={id} opacity={bright?1:.4}>
 {Array.from({length:count},(_,i)=><circle key={i} className="pulseDot" r={level?3.8:3.4} fill={level?tint:'#0a1321'} stroke={level?'#071321':tint} strokeWidth={level?1.4:2.2}
 style={{offsetPath:'path("'+path+'")',animationDuration:seconds+'s',animationDelay:-(i+.28)*seconds/count+'s',animationPlayState:stop?'paused':'running'}}/>)}</g>
 })}
 </g>
 {!side&&<><text x="850" y="25" fill="#93bdff">État suivant</text><text x="571" y="298" fill="#bfabff">Gradients</text><text x="1019" y="166" textAnchor="middle" fill="#d6e6ff">{meaning}</text></>}
 {nodes.map(n=><g role="button" aria-label={n.label} aria-pressed={focus===n.id} tabIndex={0} key={n.id} opacity={current?(current.a===n.id||current.b===n.id?1:.3):lit(n.id)?1:.36} transform={'translate('+n.x+' '+(n.y-H/2)+')'} onClick={()=>pick(n.id)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick(n.id)}}}>
 <rect width={W} height={H} rx="9" fill={focus===n.id?'#214065':'#101f32'} stroke={colors[n.c]} strokeOpacity={focus===n.id?1:.65} strokeWidth={focus===n.id?2.5:1}/>
 <circle cx="12" cy="16" r="3" fill={colors[n.c]}/><text x={W/2+3} y="22" textAnchor="middle" fontSize="13" fontWeight="600" fill="#edf5ff">{n.label}</text><text x={W/2} y="42" textAnchor="middle" fill={colors[n.c]}>{n.sub}</text></g>)}
 </svg></div>
 {!current&&pieces.length>0&&<div className="timeBudget"><div>{pieces.map(([label,v,color])=><i key={label} style={{background:color,width:(100*v/total)+'%'}}/>)}</div>{pieces.map(([label,v,color])=><span key={label}><b style={{color}}>●</b> {label}　{fmt(v)} ms</span>)}<span>Inférence + environnement　<b>{fmt(total)} ms</b></span></div>}
 {current?<div className="pfoot delay"><button onClick={()=>choose('')}>Tout afficher</button><b>{name(current.a)} → {name(current.b)}</b><span>{current.kind}</span>{current.level>0&&<><strong style={{color:current.color}}>{duration(current.ms)}</strong><svg width="112" height="28" aria-label="Historique des délais"><polyline points={current.vals.map((v:number,i:number)=>[2+108*i/Math.max(1,current.vals.length-1),26-23*v/Math.max(.0001,...current.vals)].join(',')).join(' ')} stroke={current.color} strokeWidth="1.6" fill="none"/></svg><span>Médiane {duration(current.median)} · P95 {duration(current.high)} · {current.vals.length} pas</span></>}</div>:<div className="pfoot">{focus?<><button onClick={()=>F('')}>Tout afficher</button>{edges.filter(e=>e.b===focus).map(e=>name(e.a)).join(' + ')} → <b>{name(focus)}</b> → {edges.filter(e=>e.a===focus).map(e=>name(e.b)).join(' + ')||'Fin de branche'}</>:side?'Sélectionnez un module pour isoler ses entrées et sorties. La prévision est une branche auxiliaire.':'Cliquez sur Acteur ou Critic pour ouvrir le réseau. Pointillés = retour.'}<span>Flèche cliquable · délai et historique</span></div>}
 </div>
}
