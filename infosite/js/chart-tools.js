/* TradingView-style indicators and fully editable chart drawings for VSV. */
(function(){
  "use strict";
  var T={tool:"cursor",drawings:[],overlay:[],chips:[],draft:null,svg:null,hint:null,selected:null,edit:null,ind:{ema20:false,ema50:false,ema200:false,volume:false,volanom:false},series:{}};
  var STORE="vsv_chart_drawings";
  /* Повна історія дій, як у редакторі TradingView: створення, переміщення,
     ручки, колір, підпис, видалення й очищення — одна зворотна операція. */
  var HISTORY={past:[],future:[],limit:80};
  function historyUI(){var u=document.getElementById("tv-undo-draw"),r=document.getElementById("tv-redo-draw");if(u)u.disabled=!HISTORY.past.length;if(r)r.disabled=!HISTORY.future.length}
  function historyReset(){HISTORY.past=[];HISTORY.future=[];historyUI()}
  function historyCommit(before){if(!before)return;var after=clone(T.drawings),a=JSON.stringify(before),b=JSON.stringify(after);if(a===b)return;HISTORY.past.push(before);if(HISTORY.past.length>HISTORY.limit)HISTORY.past.shift();HISTORY.future=[];historyUI()}
  function historyMove(redo){var from=redo?HISTORY.future:HISTORY.past,to=redo?HISTORY.past:HISTORY.future;if(!from.length)return;var current=clone(T.drawings),next=from.pop();to.push(current);T.drawings=next;T.selected=null;T.edit=null;T.draft=null;save();activate("cursor");historyUI()}
  function clone(v){return JSON.parse(JSON.stringify(v))}
  function esc(s){return String(s).replace(/[&<>"']/g,function(c){return{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]})}
  function uid(){return "d"+Date.now().toString(36)+Math.random().toString(36).slice(2,7)}
  function currentIW(){return window.VSV_HOOK&&window.VSV_HOOK.IW}
  /* ✏️ 01.12: малюнки зберігаються на СЕРВЕРІ — окремо для кожного користувача і
     кожної монети його WATCHLIST (/api/me/drawings). localStorage — лише запасна
     копія для перегляду без входу. Прибрали монету з WATCHLIST → її малюнки теж. */
  var SRV={on:false,loaded:false,sent:{},timer:null,wl:null};
  var DIRTY_STORE="vsv_chart_drawings_dirty";
  function dirtyRead(){try{return JSON.parse(localStorage.getItem(DIRTY_STORE)||"{}")||{}}catch(e){return{}}}
  function dirtyWrite(v){try{localStorage.setItem(DIRTY_STORE,JSON.stringify(v))}catch(e){}}
  function hook(){return window.VSV_HOOK||{}}
  function curSym(iw){iw=iw||currentIW();return iw?(iw.view||iw.sel||""):""}
  function coinItems(sym){return T.drawings.filter(function(d){return d.symbol===sym}).map(function(d){var o=clone(d);delete o.x1;delete o.x2;delete o.y1;delete o.y2;if(o.points)o.points=o.points.map(function(q){return{l:q.l,t:q.t,p:q.p}});return o})}
  function flush(){
    SRV.timer=null;if(!SRV.on||!hook().drawSave)return;
    var syms={};T.drawings.forEach(function(d){syms[d.symbol]=1});Object.keys(SRV.sent).forEach(function(k){syms[k]=1});
    Object.keys(syms).forEach(function(sym){
      if(SRV.wl&&SRV.wl.indexOf(sym)<0)return;
      var items=coinItems(sym),js=JSON.stringify(items),dirty=dirtyRead();
      if(SRV.pending&&SRV.pending[sym]===js)return;
      if((SRV.sent[sym]||"[]")===js){if(dirty[sym]){delete dirty[sym];dirtyWrite(dirty)}return}
      SRV.pending=SRV.pending||{};SRV.pending[sym]=js;var request=hook().drawSave(sym,items);
      if(request&&request.then)request.then(function(d){
        if(SRV.pending[sym]===js)delete SRV.pending[sym];
        if(!d||d.ok===false)return;
        SRV.sent[sym]=js;if(JSON.stringify(coinItems(sym))!==js)return;
        var q=dirtyRead();delete q[sym];dirtyWrite(q);
      },function(){if(SRV.pending[sym]===js)delete SRV.pending[sym]});
    });
  }
  function save(skipDirty){try{localStorage.setItem(STORE,JSON.stringify(T.drawings))}catch(e){}if(!skipDirty){var sym=curSym();if(sym){var q=dirtyRead();q[sym]=1;dirtyWrite(q)}}if(SRV.on){clearTimeout(SRV.timer);SRV.timer=setTimeout(flush,500)}}
  function srvLoad(){
    if(SRV.loaded||!hook().drawLoad)return;SRV.loaded=true;
    hook().drawLoad().then(function(store){
      if(!store){SRV.loaded=false;return}
      var local=T.drawings.slice(),migr=false;try{migr=localStorage.getItem("vsv_draw_migrated")==="1"}catch(e){}
      var srv=[];Object.keys(store).forEach(function(sym){(store[sym]||[]).forEach(function(d){d.symbol=sym;srv.push(d)})});
      SRV.on=true;
      var dirty=dirtyRead();
      if(!Object.keys(store).length&&!migr&&local.length){
        /* перший вхід: локальні малюнки монет WATCHLIST переносимо на сервер один раз */
        T.drawings=local.filter(function(d){return !SRV.wl||SRV.wl.indexOf(d.symbol)>=0});
      }else{
        /* Незавершений перед reload POST має пріоритет над старою серверною
           копією. Це стосується і видалення: порожній локальный список для
           dirty-symbol не замінюється «воскреслими» серверними об’єктами. */
        T.drawings=srv.filter(function(d){return !dirty[d.symbol]}).concat(local.filter(function(d){return dirty[d.symbol]&&(!SRV.wl||SRV.wl.indexOf(d.symbol)>=0)}));
      }
      try{localStorage.setItem("vsv_draw_migrated","1")}catch(e){}
      SRV.sent={};Object.keys(store).forEach(function(sym){SRV.sent[sym]=JSON.stringify(store[sym]||[])});
      T.selected=null;historyReset();save(true);render();
    });
  }
  function load(){try{var d=JSON.parse(localStorage.getItem(STORE)||"[]");if(Array.isArray(d))T.drawings=d.filter(function(x){return x&&x.id&&x.symbol&&x.type})}catch(e){}}
  function syncWl(wl){
    wl=(wl||[]).map(function(x){return String(x).toUpperCase()});
    var prev=SRV.wl;SRV.wl=wl;
    if(prev){var gone=prev.filter(function(x){return wl.indexOf(x)<0});
      if(gone.length){T.drawings=T.drawings.filter(function(d){return gone.indexOf(d.symbol)<0});gone.forEach(function(x){delete SRV.sent[x]});if(T.selected&&!T.drawings.some(function(d){return d.id===T.selected}))T.selected=null;try{localStorage.setItem(STORE,JSON.stringify(T.drawings))}catch(e){}render()}}
    srvLoad();
  }
  try{var saved=JSON.parse(localStorage.getItem("vsv_chart_indicators")||"null");if(saved)Object.assign(T.ind,saved)}catch(e){}
  /* 24.11: «Обсяг» і «Аномалії обсягу» — завжди ВИМКНЕНІ на відкритті сторінки, діють лише поки вікно відкрите (вибір не запамʼятовується). */
  T.ind.volume=false;T.ind.volanom=false;
  load();
  function priceFmt(v){var iw=currentIW(),d=iw&&iw.prec!=null?iw.prec:4;return Number(v).toFixed(Math.min(d,6))}
  function barsBetween(iw,t1,t2,l1,l2){
    var a=null,b=null;if(window.VSV_TIME){a=VSV_TIME.t2l(iw,t1);b=VSV_TIME.t2l(iw,t2)}
    if(a==null)a=Number(l1);if(b==null)b=Number(l2);
    return a!=null&&b!=null&&isFinite(a)&&isFinite(b)?Math.max(0,Math.round(Math.abs(b-a))):0;
  }
  function point(iw,e){
    var r=T.svg.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,ts=iw.chart.timeScale();
    var t=ts.coordinateToTime(x),p=iw.series.coordinateToPrice(y),l=ts.coordinateToLogical?ts.coordinateToLogical(x):null;
    /* 01.12: точка = ЧАС (не номер свічки) — однаково стоїть на будь-якому TF. */
    if(l!=null&&window.VSV_TIME){var lf=window.VSV_TIME.x2l(iw,x);if(lf!=null)l=lf;var tc=window.VSV_TIME.l2t(iw,l);if(tc!=null)return{x:x,y:y,t:tc,p:p,l:l}}
    /* Права область за останнім баром: час обчислюємо через логічний індекс,
       щоб об’єкти можна було малювати де завгодно, без «прилипання». */
    var ohlc=iw.coin&&iw.coin.ohlc;
    if(ohlc&&ohlc.length){
      var last=ohlc.length-1,step=ohlc.length>1?Number(ohlc[last].time)-Number(ohlc[last-1].time):0;
      if(t==null&&l!=null&&step>0)t=Number(ohlc[last].time)+Math.round(l-last)*step;
      if(t==null)t=Number(ohlc[last].time);
    }
    return{x:x,y:y,t:t,p:p,l:l};
  }
  function select(id){T.selected=id||null;var del=document.getElementById("tv-delete-draw");if(del)del.disabled=!T.selected;
    if(T.hint&&T.tool==="cursor"){T.hint.textContent=T.selected?"Перетягуйте об’єкт або його точки · Delete — видалити":"";T.hint.style.display=T.hint.textContent?"block":"none"}
    render()}
  function activate(tool){
    T.tool=tool||"cursor";T.draft=null;T.edit=null;if(T.tool==="cursor")guideHide();
    if(T.svg){T.svg.classList.toggle("active",T.tool!=="cursor");T.svg.style.pointerEvents=T.tool!=="cursor"?"auto":"none"}
    document.querySelectorAll("[data-draw]").forEach(function(b){b.classList.toggle("on",b.getAttribute("data-draw")===T.tool)});
    if(T.hint){var names={trend:"Трендова лінія: потягніть між двома точками",hline:"Горизонтальна лінія: клацніть на ціні",rect:"Прямокутник: потягніть по області",fib:"Фібоначчі: потягніть між двома цінами",arc:"Дуга: клацніть початок і кінець (або потягніть), потім рухом миші задайте вигин і клацніть",pencil:"Олівець: малюйте, не відриваючи курсор",text:"Текст: клацніть на графіку і введіть напис (Enter — зберегти, Esc — скасувати)"};T.hint.textContent=names[T.tool]||(T.selected?"Перетягуйте об’єкт або його точки · Delete — видалити":"");T.hint.style.display=T.hint.textContent?"block":"none"}
    render();
  }
  /* 01.12: x точки — ЗА ЧАСОМ (VSV_TIME), а не за номером свічки: на іншому TF
     чи після догрузки історії номер вказує на іншу свічку. Номер (l) — лише
     запас для записів без часу. */
  function xAt(iw,tm,lg){
    if(tm!=null&&window.VSV_TIME){var v=window.VSV_TIME.x(iw,tm);if(v!=null)return v}
    var ts=iw.chart.timeScale();
    if(lg!=null&&ts.logicalToCoordinate)return ts.logicalToCoordinate(lg);
    return tm!=null?ts.timeToCoordinate(tm):null;
  }
  function handle(x,y,n){return '<circle class="draw-handle" data-handle="'+n+'" cx="'+x+'" cy="'+y+'" r="4"/>'}
  function drawingHTML(d,iw,draft){
    if(!d||d.symbol!==curSym(iw))return"";
    var ts=iw.chart.timeScale(),sr=iw.series,cls="drawing"+(d.ov?" ov":"")+(draft?" draft":"")+(T.selected===d.id?" selected":"")+(d.color?" colored":""),out="",st=d.color&&/^#[0-9a-fA-F]{6}$/.test(d.color)?' style="--dc:'+d.color+'"':"";
    if(d.type==="pencil"){
      if(!d.points||d.points.length<2)return"";
      var path="",penDown=false;d.points.forEach(function(p){var x=xAt(iw,p.t,p.l),y=sr.priceToCoordinate(p.p);if(x==null||y==null){penDown=false;return}path+=(penDown?"L":"M")+x.toFixed(2)+" "+y.toFixed(2)+" ";penDown=true});path=path.trim();
      if(!path)return"";
      var pcap="";if(d.label){var m0=/^M([\d.-]+) ([\d.-]+)/.exec(path);if(m0)pcap='<text class="draw-cap" x="'+m0[1]+'" y="'+Math.max(12,Number(m0[2])-10)+'">'+esc(d.label)+'</text>'}
      return '<g class="'+cls+'"'+st+' data-id="'+esc(d.id)+'"><path class="draw-hit" d="'+path+'"/><path class="pencil-line" d="'+path+'"/>'+pcap+'</g>';
    }
    if(d.t1==null||d.p1==null)return"";
    if(d.type==="text"){
      var tx0=xAt(iw,d.t1,d.l1),ty0=sr.priceToCoordinate(d.p1);
      if(tx0==null||ty0==null||!d.text)return"";
      if(d.ov&&d.chip){chipAdd(tx0,ty0,d.text,d.color,d.dir,false);return""}
      var tw0=Math.max(24,Math.round(String(d.text).length*7.2)+10);
      return '<g class="'+cls+'"'+st+' data-id="'+esc(d.id)+'"><rect class="draw-rect-hit" x="'+(tx0-4)+'" y="'+(ty0-15)+'" width="'+tw0+'" height="21"/><text class="draw-text" x="'+tx0+'" y="'+ty0+'">'+esc(d.text)+'</text>'+handle(tx0-4,ty0-5,0)+'</g>';
    }
    /* Спочатку логічні координати (працюють і вільній правій області),
       часові — як запасний варіант для старих збережених об’єктів. */
    var xOf=function(tm,lg){return xAt(iw,tm,lg)};
    var x1=d.type==="hline"?0:xOf(d.t1,d.l1),x2=d.type==="hline"?T.svg.clientWidth:xOf(d.t2,d.l2),y1=sr.priceToCoordinate(d.p1),y2=sr.priceToCoordinate(d.p2);
    if(y1==null)return"";
    if(d.type==="trend"){
      if(x1==null||x2==null||y2==null)return"";
      out='<line class="draw-hit" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'"/><line class="draw-line" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'"/>'+handle(x1,y1,0)+handle(x2,y2,1);
    }else if(d.type==="hline"){
      out='<line class="draw-hit" x1="0" y1="'+y1+'" x2="'+T.svg.clientWidth+'" y2="'+y1+'"/><line class="draw-line" x1="0" y1="'+y1+'" x2="'+T.svg.clientWidth+'" y2="'+y1+'"/>'+(d.ov?'':'<text class="draw-label" x="8" y="'+(y1-7)+'">'+priceFmt(d.p1)+'</text>')+handle(T.svg.clientWidth/2,y1,0);
    }else if(d.type==="rect"){
      if(x1==null||x2==null||y2==null)return"";
      var x=Math.min(x1,x2),y=Math.min(y1,y2),w=Math.abs(x2-x1),h=Math.abs(y2-y1);
      out='<rect class="draw-rect-hit" x="'+x+'" y="'+y+'" width="'+Math.max(1,w)+'" height="'+Math.max(1,h)+'"/><rect class="draw-rect" x="'+x+'" y="'+y+'" width="'+Math.max(1,w)+'" height="'+Math.max(1,h)+'"/>'+(d.ov?'':'<text class="draw-label" x="'+(x+6)+'" y="'+(y+14)+'">'+priceFmt(Math.max(d.p1,d.p2))+'</text>')+handle(x1,y1,0)+handle(x2,y2,1);
    }else if(d.type==="arc"){
      /* ◠ 02.12: Дуга як у TradingView — пів-еліпс на хорді P1→P2, вигин задає
         третя точка (відстань від хорди); заливка між дугою і хордою. */
      if(x1==null||x2==null||y2==null)return"";
      var ag=arcGeom(d,x1,y1,x2,y2,xOf,sr);if(!ag)return"";
      out='<path class="draw-rect-hit" d="'+ag.path+' Z"/><path class="draw-hit" d="'+ag.path+'"/><path class="draw-rect draw-arc" d="'+ag.path+'"/>'+
        (draft&&d.ph===1?"":handle(ag.ax,ag.ay,2))+handle(x1,y1,0)+handle(x2,y2,1);
    }else if(d.type==="fib"){
      if(x1==null||x2==null||y2==null)return"";
      var left=Math.min(x1,x2),right=Math.max(x1,x2),levels=[0,.236,.382,.5,.618,.786,1];
      out='<line class="draw-hit" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'"/>';
      levels.forEach(function(l){var p=d.p1+(d.p2-d.p1)*l,y=sr.priceToCoordinate(p);if(y==null)return;out+='<line class="fib-line" x1="'+left+'" y1="'+y+'" x2="'+right+'" y2="'+y+'"/><text class="fib-label" x="'+(left+5)+'" y="'+(y-4)+'">'+l.toFixed(3)+' · '+priceFmt(p)+'</text>'});
      out+='<line class="draw-line" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke-dasharray="3 4"/>'+handle(x1,y1,0)+handle(x2,y2,1);
    }else if(d.type==="measure"){
      if(x1==null||x2==null||y2==null)return"";
      var mx=Math.min(x1,x2),my=Math.min(y1,y2),mw=Math.abs(x2-x1),mh=Math.abs(y2-y1);
      var chg=d.p2-d.p1,pct=d.p1?(chg/d.p1*100):0,mcls=chg>=0?"up":"dn";
      var bars=barsBetween(iw,d.t1,d.t2,d.l1,d.l2);
      var mdur="";
      var sec=Math.abs(Number(d.t2)-Number(d.t1));
      if(sec>0){var dd=Math.floor(sec/86400),hh=Math.floor(sec%86400/3600),mm2=Math.floor(sec%3600/60);if(dd||hh||mm2)mdur=" · "+(dd?dd+"д ":"")+(hh?hh+"г ":"")+(!dd&&mm2?mm2+"хв":"");mdur=mdur.replace(/[  ]+$/,"")}
      var df=iw.prec!=null?iw.prec:4;
      var lbl=(chg>=0?"+":"")+Number(chg).toFixed(df)+" ("+(pct>=0?"+":"")+pct.toFixed(2)+"%) · "+bars+" бар"+mdur;
      var lblW=Math.max(170,Math.round(lbl.length*6.4)+16);
      var lblY=my>36?my-10:my+mh+22;
      var lblX=Math.max(lblW/2+4,Math.min(mx+mw/2,T.svg.clientWidth-lblW/2-4));
      out='<rect class="draw-rect-hit" x="'+mx+'" y="'+my+'" width="'+Math.max(1,mw)+'" height="'+Math.max(1,mh)+'"/>'+
        '<rect class="meas-box '+mcls+'" x="'+mx+'" y="'+my+'" width="'+Math.max(1,mw)+'" height="'+Math.max(1,mh)+'"/>'+
        '<line class="draw-hit" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'"/>'+
        '<line class="meas-line" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'"/>'+
        '<rect class="meas-lbl" x="'+(lblX-lblW/2)+'" y="'+(lblY-10)+'" width="'+lblW+'" height="22" rx="4"/>'+
        '<text class="meas-txt '+mcls+'" x="'+lblX+'" y="'+(lblY+4)+'" text-anchor="middle">'+esc(lbl)+'</text>'+
        handle(x1,y1,0)+handle(x2,y2,1);
    }
    if(d.label&&out&&d.ov){
      /* 07.12: підписи тимчасової дорожньої карти — чипами без накладань.
         Горизонталь підписуємо ЛІВОРУЧ (праворуч стоїть профіль ліквідності). */
      if(d.type==="hline"){var hx=d.t1?xAt(iw,d.t1,d.l1):null;chipAdd(hx!=null&&hx>8?hx:8,y1,d.label,d.color,d.dir||"above",true)}
      else if(d.type==="rect"&&x1!=null&&y2!=null){chipAdd(Math.min(x1,x2),Math.min(y1,y2),d.label,d.color,"above",true)}
      else if(x1!=null&&x2!=null&&y2!=null){chipAdd((x1+x2)/2,(y1+y2)/2,d.label,d.color,"above",false)}
    }else if(d.label&&out){var lx=null,ly=null;
      if(d.type==="hline"){lx=Math.max(8,T.svg.clientWidth-12-String(d.label).length*6.8);ly=y1-7}
      else if(d.type==="arc"&&x1!=null&&x2!=null&&y2!=null){var ag2=arcGeom(d,x1,y1,x2,y2,xOf,sr);if(ag2){lx=ag2.ax;ly=ag2.ay+(ag2.b<0?-8:18)}}
      else if(x1!=null&&x2!=null&&y2!=null){lx=Math.min(x1,x2);ly=Math.min(y1,y2)-(d.type==="trend"?8:22);if(d.type==="trend"){lx=(x1+x2)/2;ly=(y1+y2)/2-8}}
      if(lx!=null)out+='<text class="draw-cap" x="'+lx+'" y="'+Math.max(12,ly)+'"'+(d.type==="trend"||d.type==="arc"?' text-anchor="middle"':'')+'>'+esc(d.label)+'</text>';}
    return '<g class="'+cls+'"'+st+' data-id="'+esc(d.id)+'">'+out+'</g>';
  }
  /* ◠ Геометрія дуги в пікселях (02.12 — як у TradingView): квадратична крива
     P1 → V → P2, де V = вершина (третя точка, по нормалі до хорди на відстані b),
     контрольна точка C = 2V − M (M — середина хорди), тож крива проходить рівно
     через вершину. Пласкіша за пів-еліпс і тягнеться разом із масштабом. */
  function arcGeom(d,x1,y1,x2,y2,xOf,sr){
    var dx=x2-x1,dy=y2-y1,L=Math.sqrt(dx*dx+dy*dy);if(!(L>=1))return null;
    var mx=(x1+x2)/2,my=(y1+y2)/2,ux=dx/L,uy=dy/L,nx=-uy,ny=ux,b=0;
    if(d.p3!=null&&(d.t3!=null||d.l3!=null)){var x3=xOf(d.t3,d.l3),y3=sr.priceToCoordinate(d.p3);if(x3!=null&&y3!=null)b=(x3-mx)*nx+(y3-my)*ny}
    var ax=mx+nx*b,ay=my+ny*b,path;
    if(Math.abs(b)<0.5)path="M"+x1.toFixed(2)+" "+y1.toFixed(2)+" L"+x2.toFixed(2)+" "+y2.toFixed(2);
    else{var cx=2*ax-mx,cy=2*ay-my;path="M"+x1.toFixed(2)+" "+y1.toFixed(2)+" Q"+cx.toFixed(2)+" "+cy.toFixed(2)+" "+x2.toFixed(2)+" "+y2.toFixed(2)}
    return{path:path,ax:ax,ay:ay,b:b};
  }
  /* 02.12: щокадрова звірка відображення графіка — об’єкти йдуть за графіком при
     колесі над шкалою цін, автомасштабі, вертикальному перетягуванні (бібліотека
     про це подій не дає). Перемальовуємо лише коли щось змінилось. */
  function watchMap(){
    if(T.watching)return;T.watching=true;
    (function tick(){
      requestAnimationFrame(tick);
      if(document.hidden)return;
      var iw=currentIW();if(!iw||!iw.chart||!iw.series||!T.svg||!window.VSV_TIME||!window.VSV_TIME.sig)return;
      if(!T.drawings.length&&!T.draft&&!T.overlay.length)return;
      var s=window.VSV_TIME.sig(iw);if(s!==T.sig){T.sig=s;render()}
    })();
  }
  /* 🏷 07.12: розкладка підписів дорожньої карти без накладань.
     Чип ставиться над / під своєю точкою (dir), не заходить на інші чипи,
     підписи позиції Long/Short і праву смугу (профіль ліквідності / шкала);
     не влазить у бажаному боці — пробуємо далі від точки, потім інший бік.
     Зсунутий чип з'єднується з точкою тонкою лінією. ЧИСТА chipLayout. */
  function chipAdd(x,y,text,color,dir,left){T.chips.push({x:x,y:y,text:String(text),color:color||"#cbd5e1",dir:dir==="below"?"below":"above",left:!!left})}
  function chipW(t){return Math.round(String(t).length*6.3)+14}
  function overlaps(a,b){return a.x<b.x+b.w&&a.x+a.w>b.x&&a.y<b.y+b.h&&a.y+a.h>b.y}
  function chipLayout(chips,W,H,obst){
    var H0=18,GAP=8,STEP=21,placed=(obst||[]).slice(),out=[];
    chips.slice().sort(function(a,b){return a.x-b.x}).forEach(function(c){
      var w=chipW(c.text),x=c.left?c.x+4:c.x-w/2;x=Math.max(4,Math.min(x,W-w-4));
      var sgn=c.dir==="below"?1:-1,base=c.dir==="below"?c.y+GAP:c.y-GAP-H0,best=null,tries=[];
      for(var k=0;k<6;k++)tries.push(base+sgn*k*STEP);
      var ob=c.dir==="below"?c.y-GAP-H0:c.y+GAP;for(var k2=0;k2<4;k2++)tries.push(ob-sgn*k2*STEP);
      for(var i=0;i<tries.length&&!best;i++){var y=tries[i];if(y<2||y+H0>H-2)continue;var b={x:x,y:y,w:w,h:H0};
        if(!placed.some(function(p){return overlaps(b,p)}))best=b}
      if(!best)return;placed.push(best);out.push({c:c,b:best});
    });
    return out;
  }
  function chipObstacles(){
    var r=T.svg.getBoundingClientRect(),obs=[];
    (T.svg.parentNode?T.svg.parentNode.querySelectorAll(".pos-label,.pos-box"):[]).forEach(function(el){
      var q=el.getBoundingClientRect();if(!q.width||!q.height)return;
      if(el.classList.contains("pos-box")){obs.push({x:q.left-r.left,y:q.top-r.top-1,w:q.width,h:2});obs.push({x:q.left-r.left,y:q.bottom-r.top-1,w:q.width,h:2});return}
      obs.push({x:q.left-r.left-3,y:q.top-r.top-3,w:q.width+6,h:q.height+6})});
    var lw=window.VSV_LIQ_W?Number(window.VSV_LIQ_W()):0;if(lw>0)obs.push({x:T.svg.clientWidth-lw,y:0,w:lw,h:T.svg.clientHeight});
    return obs;
  }
  function chipsHTML(){
    if(!T.chips.length)return"";
    var res=chipLayout(T.chips,T.svg.clientWidth,T.svg.clientHeight,chipObstacles());
    return '<g class="ov-chips">'+res.map(function(o){var c=o.c,b=o.b,col=/^#[0-9a-fA-F]{6}$/.test(c.color)?c.color:"#cbd5e1";
      var ty=c.dir==="below"?b.y:b.y+b.h,lx=Math.max(b.x,Math.min(c.x,b.x+b.w));
      var lead=Math.abs(ty-c.y)>10?'<line class="ov-lead" x1="'+c.x+'" y1="'+c.y+'" x2="'+lx+'" y2="'+ty+'" stroke="'+col+'"/>':"";
      return lead+'<circle class="ov-dot" cx="'+c.x+'" cy="'+c.y+'" r="2.5" fill="'+col+'"/><rect class="ov-chip" x="'+b.x+'" y="'+b.y+'" width="'+b.w+'" height="'+b.h+'" rx="4" stroke="'+col+'"/><text class="ov-chip-t" x="'+(b.x+7)+'" y="'+(b.y+12.5)+'" fill="'+col+'">'+esc(c.text)+'</text>'}).join("")+'</g>';
  }
  function render(){
    var iw=currentIW();if(!T.svg||!iw||!iw.chart||!iw.series)return;
    T.chips=[];
    var html=T.overlay.map(function(d){return drawingHTML(d,iw,false)}).join("")+T.drawings.map(function(d){return drawingHTML(d,iw,false)}).join("");
    if(T.draft)html+=drawingHTML(T.draft,iw,true);
    html+=chipsHTML();
    T.svg.innerHTML=html;T.svg.setAttribute("viewBox","0 0 "+T.svg.clientWidth+" "+T.svg.clientHeight);
    var del=document.getElementById("tv-delete-draw");if(del)del.disabled=!T.selected;
    paintColors();
  }
  /* 🎨 01.12: колір обраного об’єкта (лінії, прямокутник, Фібоначчі, олівець). */
  var COLORS=["#f5b83d","#2962ff","#00e676","#ff1744","#e040fb","#00bcd4","#ff9800","#ffffff"];
  var COLORABLE={trend:1,hline:1,rect:1,fib:1,pencil:1,text:1,arc:1};
  var ARC_COLOR="#e91e63"; /* 02.12: «Дуга» за замовчуванням — як у TradingView (рожева, заливка ~20%) */
  function paintColors(){
    var box=document.getElementById("iw-box");if(!box)return;
    var el=box.querySelector(".draw-colors");
    var d=T.selected&&T.drawings.find(function(x){return x.id===T.selected});
    if(!d||!COLORABLE[d.type]||T.tool!=="cursor"||T.edit){if(el)el.hidden=true;return}
    if(!el){
      el=document.createElement("div");el.className="draw-colors";el.setAttribute("role","toolbar");el.setAttribute("aria-label","Колір об’єкта");
      el.innerHTML='<span class="dc-lbl">Колір</span>'+COLORS.map(function(c){return '<button type="button" class="dc-sw" data-c="'+c+'" style="--sw:'+c+'" title="'+c+'"></button>'}).join("")+'<label class="dc-own" title="Свій колір"><input type="color" value="#f5b83d"></label><button type="button" class="dc-cap" title="Підпис об’єкта">✎ Підпис</button>';
      el.addEventListener("pointerdown",function(e){e.stopPropagation()});
      el.addEventListener("click",function(e){var b=e.target.closest(".dc-sw");if(b)setColor(b.getAttribute("data-c"));if(e.target.closest(".dc-cap"))editCaption()});
      el.querySelector("input").addEventListener("input",function(e){setColor(e.target.value)});
      box.appendChild(el);
    }
    el.hidden=false;var cur=(d.color||"").toLowerCase();
    el.querySelectorAll(".dc-sw").forEach(function(b){b.classList.toggle("on",b.getAttribute("data-c")===cur)});
    var inp=el.querySelector("input");if(inp&&cur&&inp.value!==cur)inp.value=cur;
    var cb=el.querySelector(".dc-cap");if(cb)cb.textContent=d.type==="text"?"✎ Текст":(d.label?"✎ Підпис ✓":"✎ Підпис");
  }
  /* ✍️ 01.12: текст на графіку і підписи об’єктів — поле вводу просто на графіку. */
  var TEXT_MAX=120;
  function textInput(x,y,init,done){
    var box=document.getElementById("iw-box");if(!box)return;
    var old=box.querySelector(".draw-input");if(old)old.remove();
    var inp=document.createElement("input");inp.type="text";inp.className="draw-input";inp.maxLength=TEXT_MAX;inp.value=init||"";
    inp.placeholder="Введіть текст · Enter";
    /* 01.12: стилі позиції — інлайном: поле НЕ в потоці сторінки (інакше розтягує блок графіка, і графік «стрибає») */
    var _w=Math.min(220,Math.max(120,box.clientWidth-16));
    Object.assign(inp.style,{position:"absolute",zIndex:"48",margin:"0",width:_w+"px",height:"26px",boxSizing:"border-box",
      left:Math.max(4,Math.min(x,box.clientWidth-_w-4))+"px",top:Math.max(4,Math.min(y-13,box.clientHeight-30))+"px"});
    var fin=false;function end(ok){if(fin)return;fin=true;var v=inp.value.replace(/[\u0000-\u001f]/g,"").trim().slice(0,TEXT_MAX);inp.remove();done(ok,v)}
    inp.addEventListener("pointerdown",function(e){e.stopPropagation()});
    inp.addEventListener("keydown",function(e){e.stopPropagation();if(e.key==="Enter"){e.preventDefault();end(true)}else if(e.key==="Escape"){e.preventDefault();end(false)}});
    var born=Date.now();inp.addEventListener("blur",function(){if(Date.now()-born<500){setTimeout(function(){if(!fin)inp.focus()},0);return}end(true)});
    box.appendChild(inp);setTimeout(function(){try{inp.focus({preventScroll:true})}catch(e){inp.focus()}inp.select()},0);
  }
  function editCaption(){
    var d=T.selected&&T.drawings.find(function(x){return x.id===T.selected});if(!d)return;
    var box=document.getElementById("iw-box"),pal=box&&box.querySelector(".draw-colors"),r=pal?pal.getBoundingClientRect():null,rb=box.getBoundingClientRect();
    var x=r?r.left-rb.left:20,y=r?r.bottom-rb.top+22:40;
    textInput(x,y,d.type==="text"?d.text:(d.label||""),function(ok,v){
      if(!ok)return;var before=clone(T.drawings);
      if(d.type==="text"){if(!v){removeSelected();return}d.text=v}else if(v)d.label=v;else delete d.label;
      historyCommit(before);save();render();
    });
  }
  function setColor(c){
    if(!/^#[0-9a-fA-F]{6}$/.test(c||""))return;
    var d=T.selected&&T.drawings.find(function(x){return x.id===T.selected});if(!d)return;
    var before=clone(T.drawings);d.color=c.toLowerCase();historyCommit(before);save();render();
  }
  /* ✛ 01.12: пунктирні напрямні від курсора (як у TradingView) — під час малювання,
     лінійки, постановки позиції і перетягування точок; мітки ціни й часу на шкалах. */
  var GUIDE={on:false,el:null};
  function guideActive(box){return T.tool!=="cursor"||!!T.edit||box.classList.contains("measuring")||box.style.cursor==="crosshair"}
  function chartCross(iw,show){try{iw.chart.applyOptions({crosshair:{vertLine:{visible:show,labelVisible:show},horzLine:{visible:show,labelVisible:show}}})}catch(e){}}
  function guideHide(){var iw=currentIW();if(GUIDE.el)GUIDE.el.style.display="none";if(GUIDE.on&&iw&&iw.chart)chartCross(iw,true);GUIDE.on=false}
  function guideMove(e){
    var iw=currentIW(),box=document.getElementById("iw-box");if(!iw||!iw.chart||!iw.series||!box)return;
    if(!guideActive(box)){if(GUIDE.on)guideHide();return}
    var r=box.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
    var psw=0,tsh=0;try{psw=iw.chart.priceScale("right").width()||0}catch(er){}try{tsh=iw.chart.timeScale().height()||0}catch(er){}
    var W=box.clientWidth-psw,H=box.clientHeight-tsh;
    if(x<0||y<0||x>W||y>H){guideHide();return}
    if(!GUIDE.el){GUIDE.el=document.createElementNS("http://www.w3.org/2000/svg","svg");GUIDE.el.setAttribute("class","tv-guides");box.appendChild(GUIDE.el)}
    if(!GUIDE.on){chartCross(iw,false);GUIDE.on=true}
    var pr=iw.series.coordinateToPrice(y),tm=null;try{tm=iw.chart.timeScale().coordinateToTime(x)}catch(er){}
    if(tm==null&&T.svg){try{tm=point(iw,e).t}catch(er){}}
    var pl=pr!=null?priceFmt(pr):"",tl=tm!=null&&hook().fmtTime?hook().fmtTime(Number(tm)):"";
    var tw=Math.max(60,tl.length*6.6+12),tx=Math.max(0,Math.min(x-tw/2,W-tw));
    GUIDE.el.style.display="block";GUIDE.el.setAttribute("viewBox","0 0 "+box.clientWidth+" "+box.clientHeight);
    GUIDE.el.innerHTML='<line class="g-ln" x1="0" y1="'+y+'" x2="'+W+'" y2="'+y+'"/><line class="g-ln" x1="'+x+'" y1="0" x2="'+x+'" y2="'+H+'"/>'+
      (pl?'<rect class="g-lbl" x="'+W+'" y="'+(y-9)+'" width="'+Math.max(psw,52)+'" height="18" rx="2"/><text class="g-txt" x="'+(W+5)+'" y="'+(y+4)+'">'+esc(pl)+'</text>':"")+
      (tl?'<rect class="g-lbl" x="'+tx+'" y="'+H+'" width="'+tw+'" height="'+Math.max(tsh,18)+'" rx="2"/><text class="g-txt" x="'+(tx+tw/2)+'" y="'+(H+13)+'" text-anchor="middle">'+esc(tl)+'</text>':"");
  }
  function finishDraft(){
    if(!T.draft)return;
    var d=T.draft,before=T.gestureBefore;
    if(d.type==="pencil"&&(!d.points||d.points.length<2)){T.draft=null;T.gestureBefore=null;render();return}
    if(d.type==="arc")delete d.ph;
    if(d.type!=="hline"&&d.type!=="pencil"&&Math.abs(d.x1-d.x2)<4&&Math.abs(d.y1-d.y2)<4){T.draft=null;T.gestureBefore=null;render();return}
    delete d.x1;delete d.x2;delete d.y1;delete d.y2;
    T.drawings.push(d);T.draft=null;T.gestureBefore=null;historyCommit(before);save();select(d.id);activate("cursor");
  }
  function removeSelected(){
    if(!T.selected)return;var before=clone(T.drawings);T.drawings=T.drawings.filter(function(d){return d.id!==T.selected});T.selected=null;historyCommit(before);save();activate("cursor");
  }
  function beginEdit(d,handleIndex,e){
    var wasSelected=T.selected===d.id;
    T.selected=d.id;T.edit={id:d.id,handle:handleIndex==null?null:Number(handleIndex),start:point(currentIW(),e),clientX:e.clientX,clientY:e.clientY,original:clone(d),before:clone(T.drawings)};
    try{T.svg.setPointerCapture(e.pointerId)}catch(x){}
    /* Другий клік подвійного кліку не замінює SVG-вузол під курсором.
       Інакше браузер втрачає dblclick і редактор підпису не відкривається. */
    if(!wasSelected)render();else paintColors();
  }
  function moveEdit(iw,e){
    var ed=T.edit,d=T.drawings.find(function(x){return x.id===ed.id});if(!d)return;
    var p=point(iw,e),s=ed.start,dt=p.t!=null&&s.t!=null?p.t-s.t:0,dp=p.p-s.p,dl=p.l!=null&&s.l!=null?p.l-s.l:0;
    if(d.type==="pencil"){
      d.points=ed.original.points.map(function(q){return{l:q.l!=null?q.l+dl:q.l,t:q.t!=null?q.t+dt:q.t,p:q.p+dp}});render();return;
    }
    var ol1=ed.original.l1,ol2=ed.original.l2;
    if(d.type==="text"){d.t1=ed.original.t1+dt;d.p1=ed.original.p1+dp;if(ol1!=null)d.l1=ol1+dl;d.t2=d.t1;d.p2=d.p1;d.l2=d.l1;render();return}
    if(ed.handle===0){d.t1=ed.original.t1+dt;d.p1=ed.original.p1+dp;if(ol1!=null)d.l1=ol1+dl;if(d.type==="hline"){d.t2=d.t1;d.p2=d.p1;d.l2=d.l1}}
    else if(ed.handle===1){d.t2=ed.original.t2+dt;d.p2=ed.original.p2+dp;if(ol2!=null)d.l2=ol2+dl}
    else if(ed.handle===2){d.t3=ed.original.t3+dt;d.p3=ed.original.p3+dp;if(ed.original.l3!=null)d.l3=ed.original.l3+dl}
    else{if(d.type==="arc"){d.t3=ed.original.t3+dt;d.p3=ed.original.p3+dp;if(ed.original.l3!=null)d.l3=ed.original.l3+dl}d.t1=ed.original.t1+dt;d.p1=ed.original.p1+dp;d.t2=ed.original.t2+dt;d.p2=ed.original.p2+dp;if(ol1!=null)d.l1=ol1+dl;if(ol2!=null)d.l2=ol2+dl}
    render();
  }
  function initDrawings(iw){
    var box=document.getElementById("iw-box");if(!box)return;
    /* Перестворення графіка не повинно накопичувати підписки й observers. */
    if(T.lifecycle){try{T.lifecycle.chart.timeScale().unsubscribeVisibleLogicalRangeChange(T.lifecycle.range)}catch(e){}try{T.lifecycle.chart.unsubscribeCrosshairMove(T.lifecycle.cross)}catch(e){}try{if(T.lifecycle.ro)T.lifecycle.ro.disconnect()}catch(e){}}
    T.lifecycle=null;T.edit=null;T.draft=null;T.gestureBefore=null;T.lastTap=null;
    box.querySelectorAll(".tv-drawings,.drawing-hint").forEach(function(el){el.remove()});
    T.svg=null;T.hint=null;
    T.svg=document.createElementNS("http://www.w3.org/2000/svg","svg");T.svg.setAttribute("class","tv-drawings");T.svg.setAttribute("aria-label","Шар малювання");box.appendChild(T.svg);
    T.hint=document.createElement("div");T.hint.className="drawing-hint";T.hint.style.display="none";box.appendChild(T.hint);
    T.svg.addEventListener("pointerdown",function(e){
      if(e.button!==0)return;var node=e.target.closest?e.target.closest(".drawing"):null;
      if(T.tool==="cursor"){
        if(!node)return;var d=T.drawings.find(function(x){return x.id===node.getAttribute("data-id")});if(!d)return;
        e.preventDefault();e.stopPropagation();var h=e.target.getAttribute&&e.target.getAttribute("data-handle");beginEdit(d,h,e);return;
      }
      var p=point(iw,e);if(p.p==null)return;e.preventDefault();e.stopPropagation();try{T.svg.setPointerCapture(e.pointerId)}catch(x){}
      if(T.draft&&T.draft.type==="arc"){var ad=T.draft;
        if(ad.ph===1){ad.t2=p.t;ad.p2=p.p;ad.l2=p.l;ad.x2=p.x;ad.y2=p.y;arcPhase2(ad)}
        else{ad.t3=p.t;ad.p3=p.p;ad.l3=p.l;ad.ph=3}
        render();return}
      T.gestureBefore=clone(T.drawings);
      var d={id:uid(),type:T.tool,symbol:curSym(iw),t1:p.t,p1:p.p,t2:p.t,p2:p.p,l1:p.l,l2:p.l,x1:p.x,x2:p.x,y1:p.y,y2:p.y};
      if(T.tool==="pencil")d.points=[{l:p.l,t:p.t,p:p.p,x:p.x,y:p.y}];
      if(T.tool==="text"){var tp=p,beforeText=T.gestureBefore;T.gestureBefore=null;activate("cursor");textInput(tp.x,tp.y,"",function(ok,v){if(!ok||!v)return;var td={id:uid(),type:"text",symbol:curSym(iw),t1:tp.t,p1:tp.p,l1:tp.l,t2:tp.t,p2:tp.p,l2:tp.l,text:v};T.drawings.push(td);historyCommit(beforeText);save();select(td.id);render()});return}
      if(T.tool==="arc"){d.ph=1;d.color=ARC_COLOR}
      if(T.tool==="hline"){var beforeH=T.gestureBefore;delete d.x1;delete d.x2;delete d.y1;delete d.y2;T.drawings.push(d);T.gestureBefore=null;historyCommit(beforeH);save();select(d.id);activate("cursor")}else{T.draft=d;render()}
    });
    T.svg.addEventListener("pointermove",function(e){
      try{var r0=T.svg.getBoundingClientRect(),pr=iw.series.coordinateToPrice(e.clientY-r0.top),tm=iw.chart.timeScale().coordinateToTime(e.clientX-r0.left);if(pr!=null&&tm!=null&&iw.chart.setCrosshairPosition)iw.chart.setCrosshairPosition(pr,tm,iw.series)}catch(x){}
      if(T.edit){e.preventDefault();moveEdit(iw,e);return}
      if(!T.draft)return;var p=point(iw,e);if(p.p==null)return;
      if(T.draft.type==="pencil"){var pts=T.draft.points,last=pts[pts.length-1];if(!last||Math.abs(last.x-p.x)+Math.abs(last.y-p.y)>2){pts.push({l:p.l,t:p.t,p:p.p,x:p.x,y:p.y})}if(pts.length>1200)pts.splice(1,1)}else if(T.draft.type==="arc"&&T.draft.ph>=2){T.draft.t3=p.t;T.draft.p3=p.p;T.draft.l3=p.l}else{T.draft.t2=p.t;T.draft.p2=p.p;T.draft.l2=p.l;T.draft.x2=p.x;T.draft.y2=p.y}
      e.preventDefault();render();
    });
    function up(e){if(T.edit){
      var ed=T.edit,beforeEdit=ed.before,moved=Math.abs(e.clientX-ed.clientX)+Math.abs(e.clientY-ed.clientY)>6;
      T.edit=null;historyCommit(beforeEdit);save();paintColors();e.preventDefault();
      /* setPointerCapture перенаправляє native dblclick на сам SVG. Визначаємо
         подвійний клік за id і двома короткими pointerup без переміщення. */
      if(ed.handle==null&&!moved){var now=Date.now(),tap=T.lastTap;
        if(tap&&tap.id===ed.id&&now-tap.time<=450&&Math.abs(e.clientX-tap.x)+Math.abs(e.clientY-tap.y)<=8){T.lastTap=null;editCaption()}
        else T.lastTap={id:ed.id,time:now,x:e.clientX,y:e.clientY};
      }else T.lastTap=null;
      return
    }if(!T.draft)return;e.preventDefault();
      var ad=T.draft;if(ad.type==="arc"){
        if(ad.ph===1){if(Math.abs(ad.x1-ad.x2)>=4||Math.abs(ad.y1-ad.y2)>=4)arcPhase2(ad);render();return}
        if(ad.ph!==3)return}
      finishDraft()}
    /* ◠ хорду зафіксовано → вигин, стартуємо з прямої (третя точка = середина хорди). */
    function arcPhase2(ad){ad.ph=2;ad.t3=ad.t1!=null&&ad.t2!=null?(ad.t1+ad.t2)/2:(ad.t1!=null?ad.t1:ad.t2);ad.p3=(ad.p1+ad.p2)/2;ad.l3=ad.l1!=null&&ad.l2!=null?(ad.l1+ad.l2)/2:null}
    T.svg.addEventListener("pointerup",up);T.svg.addEventListener("pointercancel",function(){if(T.edit){var d=T.drawings.find(function(x){return x.id===T.edit.id});if(d)Object.assign(d,T.edit.original);T.edit=null}T.draft=null;T.gestureBefore=null;render()});
    T.svg.addEventListener("pointerleave",function(){try{if(iw.chart.clearCrosshairPosition)iw.chart.clearCrosshairPosition()}catch(x){}});
    if(!box.__drawBound){box.__drawBound=true;
      /* ✏️ 01.12: клік по порожньому місцю графіка знімає виділення (об’єкт не світиться
         постійно); клік по об’єкту — знову виділяє. */
      box.addEventListener("pointerdown",function(e){
        if(T.tool!=="cursor"||!T.selected)return;
        var t=e.target;if(t&&t.closest&&(t.closest(".drawing")||t.closest(".draw-colors")))return;
        select(null);
      },true);
      box.addEventListener("dblclick",function(e){
        var n=e.target&&e.target.closest?e.target.closest(".drawing"):null;if(!n)return;
        var d=T.drawings.find(function(x){return x.id===n.getAttribute("data-id")});if(!d)return;
        e.preventDefault();e.stopPropagation();select(d.id);render();editCaption();
      },true);
      box.addEventListener("pointermove",guideMove,true);
      box.addEventListener("pointerleave",guideHide);
    }
    var onRange=function(){render()},onCross=function(){render()},ro=null;
    iw.chart.timeScale().subscribeVisibleLogicalRangeChange(onRange);iw.chart.subscribeCrosshairMove(onCross);
    watchMap();
    if(window.ResizeObserver){ro=new ResizeObserver(function(){render()});ro.observe(box)}
    T.lifecycle={chart:iw.chart,range:onRange,cross:onCross,ro:ro};
    T.selected=null;activate(T.tool);historyUI();render();
  }
  function ema(data,n){var out=[],k=2/(n+1),prev=null;data.forEach(function(b,i){var v=i?b.close*k+prev*(1-k):b.close;prev=v;if(i>=n-1)out.push({time:b.time,value:v})});return out}
  function saveInd(){try{var o=Object.assign({},T.ind);delete o.volume;delete o.volanom;localStorage.setItem("vsv_chart_indicators",JSON.stringify(o))}catch(e){}}
  function ensureIndicatorSeries(iw){
    if(T.seriesIW===iw.chart){Object.keys(T.series).forEach(function(k){try{iw.chart.removeSeries(T.series[k])}catch(e){}})}
    T.seriesIW=iw.chart;T.series={};var opts={lastValueVisible:false,priceLineVisible:false,crosshairMarkerVisible:false,lineWidth:1};
    if(T.ind.ema20)T.series.ema20=iw.chart.addLineSeries(Object.assign({color:"#f0b90b",title:"EMA 20"},opts));
    if(T.ind.ema50)T.series.ema50=iw.chart.addLineSeries(Object.assign({color:"#2962ff",title:"EMA 50"},opts));
    if(T.ind.ema200)T.series.ema200=iw.chart.addLineSeries(Object.assign({color:"#ec4899",title:"EMA 200"},opts));
    /* 📊 Обсяг (покупці / продавці) малює app.js — тут лише перемикач. */
    if(window.VSV_HOOK&&window.VSV_HOOK.volume)window.VSV_HOOK.volume(!!T.ind.volume,!!(T.ind.volume&&T.ind.volanom));
  }
  function updateIndicators(iw,c){if(!iw||!c)return;var data=c.ohlc||[];[20,50,200].forEach(function(n){var s=T.series["ema"+n];if(s)s.setData(ema(data,n))})}
  function syncIndUI(){
    if(!T.ind.volume)T.ind.volanom=false;
    document.querySelectorAll("[data-indicator]").forEach(function(c){c.checked=!!T.ind[c.getAttribute("data-indicator")]});
    var an=document.querySelector('[data-indicator="volanom"]');
    if(an){
      var label=an.closest("label");an.disabled=!T.ind.volume;
      if(label){
        if(!label.hasAttribute("data-default-title"))label.setAttribute("data-default-title",label.getAttribute("title")||"");
        label.classList.toggle("is-disabled",an.disabled);
        label.title=an.disabled?'Спочатку увімкніть «Обсяг»':label.getAttribute("data-default-title");
      }
    }
    var sc=document.getElementById("tv-standard-candles");if(sc)sc.checked=localStorage.getItem("vsv_candle_standard")==="1"
  }
  function zoom(k){var iw=currentIW();if(!iw||!iw.chart)return;var ts=iw.chart.timeScale(),r=ts.getVisibleLogicalRange();if(!r)return;var mid=(r.from+r.to)/2,w=(r.to-r.from)*k;ts.setVisibleLogicalRange({from:mid-w/2,to:mid+w/2})}
  function closeMenu(){var m=document.getElementById("tv-indicators-menu"),b=document.getElementById("tv-indicators");if(m)m.hidden=true;if(b)b.setAttribute("aria-expanded","false")}
  function bindUI(){
    document.querySelectorAll("[data-draw]").forEach(function(b){b.addEventListener("click",function(){activate(b.getAttribute("data-draw"))})});
    var undo=document.getElementById("tv-undo-draw");if(undo)undo.addEventListener("click",function(){historyMove(false)});
    var redo=document.getElementById("tv-redo-draw");if(redo)redo.addEventListener("click",function(){historyMove(true)});
    var del=document.getElementById("tv-delete-draw");if(del)del.addEventListener("click",removeSelected);
    var clear=document.getElementById("tv-clear-draw");if(clear)clear.addEventListener("click",function(){var iw=currentIW(),before=clone(T.drawings);T.drawings=iw?T.drawings.filter(function(d){return d.symbol!==curSym(iw)}):[];T.selected=null;historyCommit(before);save();activate("cursor")});
    var zi=document.getElementById("tv-zoom-in"),zo=document.getElementById("tv-zoom-out"),rs=document.getElementById("tv-reset");if(zi)zi.addEventListener("click",function(){zoom(.8)});if(zo)zo.addEventListener("click",function(){zoom(1.25)});if(rs)rs.addEventListener("click",function(){var iw=currentIW();if(iw&&iw.chart)iw.chart.timeScale().fitContent()});
    var ib=document.getElementById("tv-indicators");if(ib)ib.addEventListener("click",function(e){e.stopPropagation();var m=document.getElementById("tv-indicators-menu"),open=m.hidden;m.hidden=!open;ib.setAttribute("aria-expanded",open?"true":"false")});
    document.querySelectorAll("[data-indicator]").forEach(function(c){c.addEventListener("change",function(){
      var key=c.getAttribute("data-indicator");
      if(key==="volanom"&&!T.ind.volume){c.checked=false;T.ind.volanom=false;syncIndUI();return}
      T.ind[key]=c.checked;if(key==="volume"&&!c.checked)T.ind.volanom=false;
      syncIndUI();saveInd();var iw=currentIW();if(iw&&iw.chart){ensureIndicatorSeries(iw);updateIndicators(iw,iw.coin)}
    })});
    var sc=document.getElementById("tv-standard-candles");if(sc)sc.addEventListener("change",function(){try{localStorage.setItem("vsv_candle_standard",sc.checked?"1":"0")}catch(e){}if(window.VSV_HOOK&&window.VSV_HOOK.applyCandles)window.VSV_HOOK.applyCandles()});
    document.addEventListener("click",function(e){if(!e.target.closest(".tv-ind-wrap"))closeMenu()});
    document.addEventListener("keydown",function(e){
      var tag=e.target&&e.target.tagName;if(tag==="INPUT"||tag==="TEXTAREA"||tag==="SELECT")return;
      var k=String(e.key||"").toLowerCase();if((e.ctrlKey||e.metaKey)&&k==="z"){e.preventDefault();historyMove(e.shiftKey);return}if((e.ctrlKey||e.metaKey)&&k==="y"){e.preventDefault();historyMove(true);return}
      if((e.key==="Delete"||e.key==="Backspace")&&T.selected){e.preventDefault();removeSelected();return}
      if(e.key==="Escape"){closeMenu();if(T.edit){var d=T.drawings.find(function(x){return x.id===T.edit.id});if(d)Object.assign(d,T.edit.original);T.edit=null;save()}if(T.draft)T.draft=null;T.gestureBefore=null;if(T.tool!=="cursor")activate("cursor");else select(null)}
    });
    syncIndUI();
  }
  /* Зовнішній API: лінійка з chart-pro завершує малювання тут —
     об’єкт стає звичайним персистентним малюнком (виділення, Delete, localStorage). */
  /* 01.12: «Обсяг» — разовий: при зміні монети вимикається. */
  function volumeOff(){if(!T.ind.volume&&!T.ind.volanom)return;T.ind.volume=false;T.ind.volanom=false;syncIndUI();if(window.VSV_HOOK&&window.VSV_HOOK.volume)window.VSV_HOOK.volume(false,false)}
  /* 🔱 07.12: ТИМЧАСОВІ об'єкти (дорожня карта сетапу) — тими самими інструментами,
     але НЕ зберігаються (ні localStorage, ні сервер) і не редагуються. */
  function setOverlay(sym,items){T.overlay=(items||[]).map(function(d,i){var o=clone(d);o.id="ov"+i;o.ov=1;o.symbol=sym;return o});T.sig=null;watchMap();render()}
  function clearOverlay(){if(!T.overlay.length)return;T.overlay=[];render()}
  window.VSV_TOOLS={chipLayout:chipLayout,volumeOff:volumeOff,syncWl:syncWl,setOverlay:setOverlay,clearOverlay:clearOverlay,addMeasure:function(m){
    var iw=currentIW();if(!iw||!m)return;
    var d={id:uid(),type:"measure",symbol:curSym(iw),t1:Number(m.t1),p1:Number(m.p1),t2:Number(m.t2),p2:Number(m.p2),
      l1:m.l1!=null?Number(m.l1):null,l2:m.l2!=null?Number(m.l2):null};
    if(!isFinite(d.t1)||!isFinite(d.p1)||!isFinite(d.t2)||!isFinite(d.p2))return;
    var before=clone(T.drawings);T.drawings.push(d);historyCommit(before);save();select(d.id);render();
  }};
  function install(){if(!window.VSV_PRO)return;var oldAttach=window.VSV_PRO.attach,oldData=window.VSV_PRO.onData;window.VSV_PRO.attach=function(iw){oldAttach(iw);initDrawings(iw);ensureIndicatorSeries(iw);updateIndicators(iw,iw.coin)};window.VSV_PRO.onData=function(iw,c){oldData(iw,c);updateIndicators(iw,c);render()};bindUI()}
  if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",install);else install();
})();
