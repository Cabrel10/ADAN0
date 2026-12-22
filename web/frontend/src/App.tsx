import {useState,useEffect} from 'react'
import Skills from './Skills'
import LiveTrade from './LiveTrade'
import './terminal.css'
const pages=[
 ['trades','Graphique','M4 7v12m0-9h3v6H4M12 2v19m-2-15h4v9h-4M19 5v14m-2-9h4v6h-4'],
 ['recherche','Recherche','M3 19l6-8 4 3 8-10M3 4v16h18'],
 ['controle','Contrôles','M12 2l9 4v6q-1 6-9 10-8-4-9-10V6zM8 12l3 3 5-6'],
 ['archives','Archives','M3 4h18v4H3zM5 8v12h14V8M10 12h4'],
 ['decisions','Décisions','M9 3h6v5H9zM12 8v4M5 16v-4h14v4M2 16h6v5H2zM16 16h6v5h-6z'],
 ['evenements','Événements','M2 12h5l3-9 4 18 3-9h5'],
 ['flux','Flux financiers','M4 20v-6h3v6zM11 20V9h3v11zM18 20V4h3v16z'],
 ['paper','Paper trading','M3 4h18v13H3zM9 21h6m-3-4v4M7 13l3-4 3 2 4-5'],
 ['reglages','Réglages','M4 6h16M4 12h16M4 18h16M8 4v4m8 2v4m-6 2v4'],
 ['live','Trade live','M3 20h18M5 16V8m6 10V3m6 13V6']
]
function route(){return Math.max(0,pages.findIndex(p=>p[0]===location.hash.slice(1)))}
export default function App(){
 const [i,set]=useState(route),[menu,toggle]=useState(false)
 useEffect(()=>{function change(){set(route());toggle(false);window.scrollTo(0,0)}
 window.addEventListener('hashchange',change);return ()=>window.removeEventListener('hashchange',change)},[])
 return <div className="desk"><header className="top"><button aria-label="Menu" aria-expanded={menu} onClick={()=>toggle(!menu)}>☰</button>
 <a href="#trades"><svg width="26" height="26" viewBox="0 0 30 30"><path fill="#6c9bff" d="M1 26L14 3h4l-4 12-6 11z"/><path fill="#38d9ba" d="M12 26l6-15 11 15h-7l-4-6-2 6z"/></svg> ADAN</a>
 <span>{pages[i][1]}</span><small>SPOT　 /　 SIMULATION</small></header>
 <nav className={menu?'opened':''}>{pages.map(([slug,label,path],j)=><a key={slug} href={'#'+slug} onClick={()=>toggle(false)} aria-current={i===j?'page':undefined}><svg viewBox="0 0 24 24"><path d={path}/></svg>{label}</a>)}<a href="/cycles18.html"><svg viewBox="0 0 24 24"><path d="M3 20h18M5 16V8m6 10V3m6 13V6"/></svg>Analyse des cycles</a></nav>
<main>{(i===0||i===2)?<><LiveTrade/><Skills page={i}/></>:i===pages.length-1?<LiveTrade/>:<Skills page={i}/>}</main></div>}
