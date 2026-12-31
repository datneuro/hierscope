(function(){
"use strict";
var VERSION="0.1.9",$=function(id){return document.getElementById(id)},F=window.FPR;
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]})}
function pct(x){return x>=.0995?Math.round(100*x)+"%":(100*x).toFixed(1)+"%"}
function pv(p){return p<.0001?"<0.0001":p<.1?p.toFixed(4):p.toFixed(3)}
function num(x){var a=Math.abs(x);return a>=1000?x.toFixed(0):a>=100?x.toFixed(1):a>=1?x.toFixed(2):x.toFixed(3)}
function cls(x){return F.verdict(x)}
/* tabs */
var tabs=[].slice.call(document.querySelectorAll("[role=tab]"));
function show(t){tabs.forEach(function(b){var on=b===t;b.setAttribute("aria-selected",on);b.tabIndex=on?0:-1;$(b.getAttribute("aria-controls")).hidden=!on})}
tabs.forEach(function(b,i){b.onclick=function(){show(b)};b.onkeydown=function(e){var d=e.key==="ArrowRight"?1:e.key==="ArrowLeft"?-1:0;if(d){var t=tabs[(i+d+tabs.length)%tabs.length];t.focus();show(t)}}});
/* line chart */
function line(el,xs,series,xlab,logx){
 var W=460,H=270,L=46,R=12,T=10,B=40,mx=Math.max(.1,Math.max.apply(null,series.map(function(s){return Math.max.apply(null,s.y)})));mx=Math.min(1,Math.ceil(mx*10)/10);
 var X=function(v){var a=logx?Math.log(v):v,b=logx?Math.log(xs[0]):xs[0],c=logx?Math.log(xs[xs.length-1]):xs[xs.length-1];return L+(a-b)/(c-b)*(W-L-R)},Y=function(v){return T+(1-v/mx)*(H-T-B)},o='',st=mx>.5?.2:mx>.2?.1:.05;
 for(var v=0;v<=mx+1e-9;v+=st)o+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+Y(v)+'" y2="'+Y(v)+'" stroke="var(--grid)"/><text x="'+(L-8)+'" y="'+(Y(v)+4)+'" text-anchor="end">'+Math.round(100*v)+'%</text>';
 var ticks=xs.filter(function(x,i){return logx?[1,2,4,8,16,32,64,128].indexOf(x)>=0||[3,6,12,24,48].indexOf(x)>=0:i%Math.ceil(xs.length/6)===0});
 ticks.forEach(function(x){o+='<text x="'+X(x)+'" y="'+(H-B+18)+'" text-anchor="middle">'+x+'</text>'});
 o+='<text x="'+(L+W-R)/2+'" y="'+(H-4)+'" text-anchor="middle">'+xlab+'</text><line x1="'+L+'" x2="'+(W-R)+'" y1="'+Y(.05)+'" y2="'+Y(.05)+'" stroke="var(--mut)" stroke-dasharray="4 4"/>';
 series.forEach(function(s,i){o+='<polyline fill="none" stroke="var(--s'+(i+1)+')" stroke-width="2" stroke-linejoin="round" points="'+xs.map(function(x,j){return X(x).toFixed(1)+","+Y(Math.min(s.y[j],mx)).toFixed(1)}).join(" ")+'"/>'});
 o+='<line class="x" y1="'+T+'" y2="'+(H-B)+'" stroke="var(--mut)" visibility="hidden"/>';
 el.innerHTML='<div class="legend">'+series.map(function(s,i){return'<span><i style="background:var(--s'+(i+1)+')"></i>'+s.name+'</span>'}).join("")+'</div><div class="ch"><svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="False-positive rate by '+xlab+'">'+o+'</svg><div class="tip" hidden></div></div>';
 var box=el.querySelector(".ch"),tip=el.querySelector(".tip"),cr=el.querySelector(".x");
 box.onpointermove=function(e){var r=box.getBoundingClientRect(),px=(e.clientX-r.left)/r.width*W,k=0;xs.forEach(function(x,i){if(Math.abs(X(x)-px)<Math.abs(X(xs[k])-px))k=i});cr.setAttribute("x1",X(xs[k]));cr.setAttribute("x2",X(xs[k]));cr.setAttribute("visibility","visible");tip.hidden=false;tip.innerHTML="<b>"+xs[k]+" "+xlab+"</b><br>"+series.map(function(s){return s.name+": "+pct(s.y[k])}).join("<br>");var l=X(xs[k])/W*r.width;tip.style.left=Math.max(0,Math.min(l+10,r.width-tip.offsetWidth))+"px";tip.style.top="8px"};
 box.onpointerleave=function(){tip.hidden=true;cr.setAttribute("visibility","hidden")};
}
/* parameters */
var P={n:["Animals or donors per group","",2,200,1,5],nw:["Animals or donors","each measured in both conditions",2,200,1,6],f:["Images per animal","",1,200,1,6],fw:["Images per animal and condition","",1,200,1,4],m:["Cells per image","",1,5000,1,20],vu:["Between animals","share of total variance (ICC)",0,.95,.01,.2],vs:["Between images","share of total variance",0,.95,.01,.1],vug:["Condition effect between animals","share of total variance",0,.95,.01,.1],mean:["Mean count per image","",.1,1e4,.1,5],su:["SD between animals","log scale",0,3,.05,.3],sf:["SD between images","log scale",0,3,.05,.5]},val={};
Object.keys(P).forEach(function(k){val[k]=P[k][5]});
function inputs(ks){return ks.map(function(k){var p=P[k];return'<label class="row"><span>'+p[0]+(p[1]?"<small>"+p[1]+"</small>":"")+'</span><input type="number" name="'+k+'" min="'+p[2]+'" max="'+p[3]+'" step="'+(p[4]===1?1:"any")+'" value="'+val[k]+'"></label>'}).join("")}
function read(form,ks){var v={},bad="";ks.forEach(function(k){var x=parseFloat(form.elements[k].value),p=P[k];if(!isFinite(x)||x<p[2]||x>p[3]||(p[4]===1&&x%1))bad=bad||p[0]+": enter "+(p[4]===1?"a whole number":"a number")+" from "+p[2]+" to "+p[3]+".";else v[k]=val[k]=x});if(!bad&&"vu"in v&&v.vu+v.vs+(v.vug||0)>=.999)bad="The shares of variance must add up to less than 1; the rest is the variation between cells.";return{v:v,bad:bad}}
var NAMES={mw:"Mann–Whitney test on all cells",row:"t-test on all cells",field:"t-test on image means",unit:"t-test on animal means",paired:"Paired t-test on animal means",lmm:"Mixed model without (1 | animal : condition)",w1:"Poisson GLMM (1 | animal), Wald",w2:"Poisson GLMM (1 | animal) + (1 | image), Wald",b1:"Poisson GLMM (1 | animal), between-within",b2:"Poisson GLMM (1 | animal) + (1 | image), between-within"};
/* plan */
var pf=$("plan"),KS={between:[["n","f","m"],["vu","vs"]],within:[["nw","fw","m"],["vu","vs","vug"]],counts:[["n","f"],["mean","su","sf"]]};
function rates(k,v){if(k==="counts")return F.counts(v,.05);var d=k==="between"?{layout:k,n:v.n,f:v.f,m:v.m,vu:v.vu,vs:v.vs}:{layout:k,n:v.nw,f:v.fw,m:v.m,vu:v.vu,vs:v.vs,vug:v.vug};var r=F.gaussian(d,.05);if(k==="between")r.splice(1,0,["mw",F.mannWhitney(d,.05)]);return k==="within"&&v.fw===1?r.filter(function(x){return x[0]!=="lmm"}):r}
function pdraw(){var k=pf.elements.k.value;$("pd").innerHTML=inputs(KS[k][0]);$("pv").innerHTML=inputs(KS[k][1]);$("pe").hidden=k==="counts";$("powp").hidden=k==="counts"}
function plan(){
 var k=pf.elements.k.value,q=read(pf,KS[k][0].concat(KS[k][1])),eff=parseFloat(pf.elements.eff.value),pw=parseFloat(pf.elements.pow.value);
 if(!q.bad&&k!=="counts"&&!(eff>0&&eff<=10&&pw>=.1&&pw<=.99))q.bad="Enter a difference from 0.05 to 10 and a power from 0.1 to 0.99.";
 $("perr").textContent=q.bad;if(q.bad){clearTimeout(plan.t);["ptab","psay","c1","c2","pows"].forEach(function(i){$(i).innerHTML=""});return}
 var v=q.v,r=rates(k,v);
 $("ptab").innerHTML="<table><thead><tr><th>Analysis</th><th class='n'>Wrong in</th><th>Verdict</th></tr></thead><tbody>"+r.map(function(x){var c=cls(x[1]);return"<tr><td>"+NAMES[x[0]]+"</td><td class='n'>"+pct(x[1])+"</td><td><span class='tag "+c[0]+"'>"+c[1]+"</span></td></tr>"}).join("")+"</tbody></table>";
 var w=r.reduce(function(a,b){return b[1]>a[1]?b:a}),use=k==="within"?(v.nw<4?"the paired t-test on animal means (primary below four paired units)":"the paired t-test on animal means, or a mixed model with (1 | animal : condition)"):k==="counts"?"the t-test on animal means of log(1 + count), or a GLMM with a parametric bootstrap":"the t-test on animal means, or a mixed model with (1 | animal) + (1 | image)";
 $("psay").innerHTML='<p class="say">'+(w[1]>.065?"The "+NAMES[w[0]]+" would be wrong in about <b>"+Math.round(100*w[1])+" of 100</b> experiments without a real difference. Use "+use+".":"With these values, no listed analysis exceeds 6.5%. "+use.charAt(0).toUpperCase()+use.slice(1)+" remain the safest choice.")+"</p>"+(k==="between"?"<p class='mut' style='margin-bottom:0'>For the Mann–Whitney row, the shares of variance refer to rank-normal scores of the cells, not to the raw values; the formula assumes that cells of the same animal and image are correlated as under a normal model.</p>":"");
 var pscope=F.recommendationScope(k==="counts"?"count":"continuous",k==="within",k==="within"?v.nw:v.n,2,false);
 $("psay").innerHTML+="<p class='mut'>Scope: "+esc(pscope.status)+". "+esc(pscope.reasons.join("; "))+"</p>";
 var fk=k==="within"?"fw":"f",nk=k==="within"?"nw":"n",ids=k==="counts"?["w1","b1"]:k==="within"?["row","field","lmm"]:["row","field"];
 function curve(key,xs){return ids.map(function(id){return{name:NAMES[id].replace("t-test on ","t-test, ").replace("Poisson GLMM (1 | animal), ","GLMM, ").replace("Mixed model without (1 | animal : condition)","mixed model without animal : condition"),y:xs.map(function(x){var o=Object.assign({},v);o[key]=x;var z=(k==="counts"?F.counts(o,.05):F.gaussian(k==="between"?{layout:k,n:o.n,f:o.f,m:o.m,vu:o.vu,vs:o.vs}:{layout:k,n:o.nw,f:o.fw,m:o.m,vu:o.vu,vs:o.vs,vug:o.vug},.05)).find(function(a){return a[0]===id});return z[1]})}})}
 var xi=[1,2,3,4,6,8,12,16,24,32],xn=[2,3,4,6,8,12,16,24,32];
 clearTimeout(plan.t);plan.t=setTimeout(function(){line($("c1"),xi,curve(fk,xi),"images per animal",true);line($("c2"),xn,curve(nk,xn),k==="within"?"animals":"animals per group",true)},30);
 if(k!=="counts"){var d=k==="between"?{layout:k,n:v.n,f:v.f,m:v.m,vu:v.vu,vs:v.vs}:{layout:k,n:v.nw,f:v.fw,m:v.m,vu:v.vu,vs:v.vs,vug:v.vug},now=F.powerUnit(d,eff,.05),rows=[1,2,3,5,10,20].map(function(f){var n=F.needN(Object.assign({},d,{f:f}),eff,pw,.05);return"<tr><td class='n'>"+f+"</td><td class='n'>"+(n||"more than 500")+"</td></tr>"}).join("");
 $("pows").innerHTML="<p>Your design detects a difference of "+eff+" SD with a power of <b>"+pct(now)+"</b>.</p><div class='scroll'><table style='max-width:430px'><thead><tr><th class='n'>Images per animal"+(k==="within"?" and condition":"")+"</th><th class='n'>"+(k==="within"?"Animals":"Animals per group")+" for "+pct(pw)+" power</th></tr></thead><tbody>"+rows+"</tbody></table></div><p class='mut'>Extra images soon stop helping; animals are what the power depends on. An ICC from a small pilot is imprecise, so repeat the calculation with lower and higher values.</p>"}
}
pf.addEventListener("input",function(e){if(e.target.name==="k")pdraw();plan()});pf.addEventListener("submit",function(e){e.preventDefault()});pdraw();plan();
/* re-read */
var rf=$("read");
function rdraw(){$("rd").innerHTML=inputs(rf.elements.k.value==="wald"?["n"]:["n","f","m","vu","vs"])}
function reread(){
 var k=rf.elements.k.value,ks=k==="wald"?["n"]:["n","f","m","vu","vs"],q=read(rf,ks),p=parseFloat(rf.elements.p.value);if(!q.bad&&!(p>0&&p<=.9))q.bad="Enter a p-value between 0 and 0.9.";$("rerr").textContent=q.bad;if(q.bad){$("rout").innerHTML="";return}
 var r=F.recal(k,p,q.v),o='<p class="say">p = '+pv(p)+" becomes <b>p = "+pv(r)+"</b>.</p>";
 if(k!=="wald"){o+="<div class='scroll'><table style='max-width:430px;margin-top:12px'><thead><tr><th class='n'>ICC of animals</th><th class='n'>Corrected p</th></tr></thead><tbody>"+[.02,.05,.1,.2,.3,.5].filter(function(x){return x+q.v.vs<.99}).map(function(x){return"<tr><td class='n'>"+x+"</td><td class='n'>"+pv(F.recal(k,p,Object.assign({},q.v,{vu:x})))+"</td></tr>"}).join("")+"</tbody></table></div>"}
 $("rout").innerHTML=o}
rf.addEventListener("input",function(e){if(e.target.name==="k")rdraw();reread()});rf.addEventListener("submit",function(e){e.preventDefault()});rdraw();reread();
/* data */
var df=$("data"),TAB=null,attempted=false,readVersion=0;
function clearResult(){
 LAST=null;
 $("dout").innerHTML="";
}
/* labels that mean "no value", as when R or Python reads the table; the exported code uses the same list */
var MISSING=["","NA","N/A","n/a","#N/A","<NA>","NaN","nan","NULL","null"];
function has(x){return MISSING.indexOf(x)<0}
function parse(t){var L=t.replace(/\r/g,"").split("\n").filter(function(x){return x.trim()});if(L.length<3)return null;var s=L[0].indexOf("\t")>=0?"\t":L[0].split(";").length>L[0].split(",").length?";":",";function sp(l){var o=[],c="",q=false;for(var i=0;i<l.length;i++){var h=l[i];if(h==='"'){if(q&&l[i+1]==='"'){c+='"';i++}else q=!q}else if(h===s&&!q){o.push(c.trim());c=""}else c+=h}o.push(c.trim());return o}
 var H=sp(L[0]),R=L.slice(1).map(sp);R.forEach(function(r){while(r.length<H.length)r.push("")});var ok=R.filter(function(r){return r.length===H.length});return{H:H,R:ok,sep:s,bad:R.length-ok.length}}
function num2(x){return x===""?NaN:Number(x)}
function load(t){readVersion++;attempted=false;clearResult();$("txt").value=t;TAB=parse(t);$("derr").textContent=TAB&&TAB.H.length>=3&&TAB.R.length>=2?"":"The table needs a header and at least three columns and two rows.";$("map").hidden=!!$("derr").textContent;if($("map").hidden)return;
 var H=TAB.H,isnum=H.map(function(_,j){var k=0;TAB.R.forEach(function(r){if(isFinite(num2(r[j])))k++});return k>.9*TAB.R.length}),lv=H.map(function(_,j){return new Set(TAB.R.map(function(r){return r[j]}).filter(has)).size});
 ["y","g","u","s","exposure"].forEach(function(n){df.elements[n].innerHTML=(n==="s"||n==="exposure"?'<option value="">None</option>':"")+H.map(function(h,j){return'<option value="'+j+'">'+esc(h)+"</option>"}).join("")});
 function g(re,ok,x){var i=H.findIndex(function(h,j){return re.test(h)&&ok(j)&&x.indexOf(j)<0});return i}
 var u=g(/(animal|mouse|mice|donor|patient|subject|unit|^id$|^u$)/i,function(){return true},[]),s=g(/(image|field|fov|scan|slice|stack|^s$)/i,function(){return true},[u]),gr=H.findIndex(function(h,j){return lv[j]===2&&j!==u&&j!==s}),y=H.findIndex(function(h,j){return isnum[j]&&lv[j]>2&&[u,s,gr].indexOf(j)<0});
 df.elements.u.value=u<0?0:u;df.elements.s.value=s<0?"":s;df.elements.g.value=gr<0?0:gr;df.elements.y.value=y<0?0:y;df.elements.exposure.value=""}
$("txt").addEventListener("input",function(){load(this.value)});
$("file").onchange=function(){readFile(this.files[0]);this.value=""};
$("demo").onclick=function(){var s=7,r=function(){s=(s*16807)%2147483647;return s/2147483647},z=function(){return Math.sqrt(-2*Math.log(r()))*Math.cos(6.283185307*r())},o="animal,group,image,area\n";for(var u=0;u<10;u++){var a=z()*9;for(var i=0;i<4;i++){var b=z()*5,m=8+Math.floor(r()*8);for(var k=0;k<m;k++)o+="m"+(u+1)+","+(u<5?"control":"treated")+",i"+(i+1)+","+(60+a+b+z()*14+(u<5?0:6)).toFixed(2)+"\n"}}load(o);TAB.name="example.csv";run()};
function plot(Y){var W=520,H=320,L=56,B=36,T=10,ys=Y.fields.map(function(f){return f.m}).concat(Y.cells.map(function(c){return c.m})),lo=Math.min.apply(null,ys),hi=Math.max.apply(null,ys),pad=(hi-lo)*.08||1;lo-=pad;hi+=pad;var yy=function(v){return T+(hi-v)/(hi-lo)*(H-T-B)},o="";
 for(var i=0;i<=4;i++){var v=lo+(hi-lo)*i/4;o+='<line x1="'+L+'" x2="'+(W-8)+'" y1="'+yy(v)+'" y2="'+yy(v)+'" stroke="var(--grid)"/><text x="'+(L-8)+'" y="'+(yy(v)+4)+'" text-anchor="end">'+num(v)+"</text>"}
 var cx=function(g){return L+(W-L-8)*(Y.groups.indexOf(g)+.5)/Y.groups.length},us=Array.from(new Set(Y.cells.map(function(c){return c.u}))),bw=(W-L-8)/Y.groups.length*.55;
 var pos=function(c){var l=Y.cells.filter(function(x){return x.g===c.g}).map(function(x){return x.u}),i=l.indexOf(c.u);return cx(c.g)+(l.length<2?0:(i/(l.length-1)-.5)*bw)};
 if(Y.layout==="within")us.forEach(function(u){var a=Y.cells.filter(function(c){return c.u===u});if(a.length===2)o+='<line x1="'+pos(a[0])+'" y1="'+yy(a[0].m)+'" x2="'+pos(a[1])+'" y2="'+yy(a[1].m)+'" stroke="var(--line)" stroke-width="1.5"/>'});
 Y.fields.forEach(function(f){if(Y.fields.length>Y.cells.length)o+='<circle cx="'+pos(f)+'" cy="'+yy(f.m)+'" r="3" fill="var(--s1)" opacity=".4"/>'});
 Y.cells.forEach(function(c){o+='<circle class="u" data-t="'+esc(c.u+", "+c.g+": mean "+num(c.m)+", "+c.k+" image(s), "+c.n+" row(s)")+'" cx="'+pos(c)+'" cy="'+yy(c.m)+'" r="7" fill="var(--s2)" stroke="var(--panel)" stroke-width="2"/>'});
 Y.groups.forEach(function(g){o+='<text x="'+cx(g)+'" y="'+(H-10)+'" text-anchor="middle">'+esc(g)+"</text>"});
 return'<div class="legend"><span><i style="background:var(--s2);height:10px;width:10px;border-radius:50%"></i>animal mean</span>'+(Y.fields.length>Y.cells.length?'<span><i style="background:var(--s1);height:7px;width:7px;border-radius:50%"></i>image mean</span>':"")+'</div><div class="ch" id="pl"><svg viewBox="0 0 '+W+" "+H+'" role="img" aria-label="Animal means by group">'+o+'</svg><div class="tip" hidden></div></div>'}
/* ---- recommended analysis (hierscope.stats.recommend, Python): outcome type from the values, then scale and test ---- */
/* whole numbers are counts unless the column name or their size marks a measurement (e.g. a volume in voxels), as _whole_is_measure in Python */
function wholeIsMeasure(v,name){name=name||"";if(/count/i.test(name))return false;if(/vol|area|size|length|diam|dist|intens|perim|surface|radius|width|height|depth|voxel|pixel/i.test(name))return true;
 if(/number|(^|_)n($|_)|(^|_)num($|_)/i.test(name))return false;if(!v.every(function(x){return x>0}))return false;var s=v.slice().sort(function(a,b){return a-b}),k=s.length>>1,med=s.length%2?s[k]:(s[k-1]+s[k])/2;return med>=1000}
function isWhole(v){return v.every(function(x){return x>=0&&Math.abs(x-Math.round(x))<1e-9})}
function inferKind(v,name){v=v.filter(isFinite);if(!v.length)return"continuous";if(v.every(function(x){return x===0||x===1}))return"binary";
 if(isWhole(v)&&!wholeIsMeasure(v,name))return"count";if(v.every(function(x){return x>=0&&x<=1}))return"proportion";
 if(v.every(function(x){return x>0})){var n=v.length,m=v.reduce(function(a,b){return a+b},0)/n,m2=0,m3=0;v.forEach(function(x){var d=x-m;m2+=d*d;m3+=d*d*d});m2/=n;m3/=n;if(m2>0&&m3/Math.pow(m2,1.5)>1)return"positive_skewed"}
 return"continuous"}
var KIND={continuous:{tr:"id",what:"continuous measurements",r:"LMM (1 | animal) + (1 | image)"},positive_skewed:{tr:"log",what:"positive values with a long right tail (skewness above 1)",r:"LMM on log(y), (1 | animal) + (1 | image)"},
 count:{tr:"log1p",what:"counts (whole numbers from 0)",r:"Poisson GLMM (1 | animal) + (1 | image)"},binary:{tr:"id",what:"0/1 values (presence or absence)",r:"binomial GLMM (1 | animal) + (1 | image)"},
 proportion:{tr:"id",what:"proportions between 0 and 1",r:"LMM (1 | animal) + (1 | image), or a beta GLMM"}};
function recNotes(kind,Y,upg){var n=[],w=Y.layout==="within";
 if(kind==="count"&&upg<=8)n.push("With "+upg+" animals per group, count mixed models report too many false positives with the Wald test and between-within degrees of freedom; the animal-level test is the primary analysis (hierscope paper, Simulation B).");
 else if(upg<=8&&F.binaryChecked(kind,w,upg))n.push("With "+upg+" animals per group the animal-level test is the primary analysis for 0/1 outcomes. In the calibration study (3–8 animals per group) it rejected in 3.4–5.1% of datasets without a difference.");
 else if(kind==="binary"&&upg<=8)n.push("Extrapolated, not calibrated by simulation: 0/1 outcomes were not simulated. By analogy with counts, with "+upg+(w?" paired animals":" animals per group")+" the animal-level test is the primary analysis.");
 else n.push("hierscope with R (napari plugin or Python package) fits the "+KIND[kind].r+(w?" with (1 | animal : condition)":"")+"; this browser app does not fit mixed models, and the animal-level test shown here is valid without them.");
 if(upg>8&&F.binaryChecked(kind,w,upg))n.push("In the calibration study of 0/1 outcomes (9–11 animals per group), the binomial mixed model with between-within degrees of freedom rejected in 5.6–7.3% of datasets without a difference and the animal-level test in 4.5–5.2%.");
 else if(kind==="binary"&&upg>8)n.push("Extrapolated, not calibrated by simulation: 0/1 outcomes were not simulated; this recommendation follows the count results by analogy.");
 if(w&&upg<4&&kind!=="count"&&kind!=="binary")n.push("With fewer than four animals the paired animal-level test kept the 5% level, the mixed model did not quite (up to 8%): report the paired test.");
 if(upg<4)n.push("Fewer than four animals per group: report the difference with its confidence interval, not only the p-value.");
 if(kind==="proportion")n.push("Proportions near 0 or 1: check that the animal means are not piled up at a bound.");
 return n}
function run(){
 clearResult();if(!TAB||$("map").hidden)return;attempted=true;var c={};["y","g","u","s","exposure"].forEach(function(k){c[k]=df.elements[k].value});var err="",tr=df.elements.tr.value,REC=null,D=TAB.R.filter(function(r){return has(r[c.g])&&has(r[c.u])&&(c.s===""||has(r[c.s]))});
 if(tr==="auto"){var raw=D.map(function(r){return num2(r[c.y])}).filter(isFinite),kd=inferKind(raw,TAB.H[c.y]);REC={kind:kd,whole:kd!=="count"&&kd!=="binary"&&raw.length>0&&isWhole(raw)};tr=KIND[kd].tr}
 if(c.exposure!==""){tr="id";REC={kind:"count",whole:false};}
 if(new Set([c.y,c.g,c.u,c.s,c.exposure].filter(function(x){return x!==""})).size<[c.y,c.g,c.u,c.s,c.exposure].filter(function(x){return x!==""}).length)err="Choose a different column for each role.";
 var rows=[];if(!err)D.forEach(function(r){var y=num2(r[c.y]);if(c.exposure!==""&&isFinite(y)){try{y=F.exposureRate(y,num2(r[c.exposure]))}catch(e){err=e.message;return}}if(tr==="log")y=y>0?Math.log(y):NaN;if(tr==="log1p")y=y>=0?Math.log1p(y):NaN;if(isFinite(y))rows.push({y:y,e:Math.abs(y)+(tr==="id"?0:1),g:r[c.g],u:r[c.u],s:c.s===""?"":r[c.s]})});
 var drop=TAB.R.length+TAB.bad-rows.length;
 if(!err&&new Set(rows.map(function(r){return r.g})).size!==2)err="Outside validated scope: the group column must have exactly two values; it has "+new Set(rows.map(function(r){return r.g})).size+" after the rows without a usable value on this scale are left out.";
 $("derr").textContent=err;if(err)return;
 var Y=F.analyse(rows,c.s!==""),g=Y.groups,vc=Y.vc,T=Y.tests;
 if(!T.unit){$("derr").textContent="Each group needs at least two animals.";return}
 var PR=F.predictTable(Y,{B:300,seed:1})||{},fp={};Object.keys(PR).forEach(function(k){if(k.charAt(0)!=="_")fp[k]=PR[k].fpr});
 if(Y.layout==="between"&&T.row){var ga=rows.filter(function(r){return r.g===g[0]}).map(function(r){return r.y}),gb=rows.filter(function(r){return r.g===g[1]}).map(function(r){return r.y});T.mw=F.mwTest(ga,gb)}
 if(Y.layout==="within"&&PR.lmm)T.lmm={};
 var tn=Y.layout==="within"?"Paired t-test on animal means":"t-test on animal means (Welch)",rw=[["row","t-test on all rows"],["mw","Mann–Whitney test on all rows"],["field","t-test on image means"],["lmm","Mixed model without (1 | animal : condition)"],["unit",tn]].filter(function(x){return T[x[0]]});
 function perr(k){if(k==="unit"&&!PR.unit)return pct(.05);var r=PR[k];return r&&isFinite(r.fpr)?pct(r.fpr)+(isFinite(r.lo)?"<small>90%: "+pct(r.lo)+"–"+pct(r.hi)+"</small>":""):"–"}
 var tab="<table><thead><tr><th>Analysis</th><th class='n'>Difference ("+esc(g[1])+" − "+esc(g[0])+")</th><th class='n'>95% CI</th><th class='n'>p</th><th class='n'>Predicted error</th><th>Use</th></tr></thead><tbody>"+rw.map(function(x){var t=T[x[0]],e=fp[x[0]],k=isFinite(e)?cls(e):["warn","Not assessed"],hasd=isFinite(t.diff);return"<tr><td>"+x[1]+"</td><td class='n'>"+(hasd?num(t.diff):"–")+"</td><td class='n'>"+(hasd?num(t.lo)+" to "+num(t.hi):"–")+"</td><td class='n'>"+(isFinite(t.p)?pv(t.p):"not run")+"</td><td class='n'>"+perr(x[0])+"</td><td><span class='tag "+k[0]+"'>"+k[1]+"</span></td></tr>"}).join("")+(Y.perm?"<tr><td>Exact "+(Y.layout==="within"?"sign-flip":"permutation")+" test of animals</td><td></td><td></td><td class='n'>"+pv(Y.perm.p)+"</td><td></td><td class='mut'>smallest possible p: "+pv(Y.perm.min)+"</td></tr>":"")+"</tbody></table>";
 var wr=T.row&&T.row.p<.05&&T.unit.p>=.05,un=T.unit,note=wr?"The row-level and animal-level tests disagree. The row test treats "+Y.N+" dependent rows as independent. The animal-level test is not significant (p = "+pv(un.p)+").":un.p<.05?"With the animals as the unit, the difference is supported (p = "+pv(un.p)+").":"With the animals as the unit, the difference is not supported (p = "+pv(un.p)+"). This does not show that there is none; see the confidence interval.";
 var sc=c.exposure!==""?" (count/exposure rates)":tr==="id"?"":tr==="log"?" after log transformation":" after log(1 + x) transformation",cnt=Y.layout==="within"?Y.nUnits+" animals ("+Y.diffs.length+" with both conditions)":g.map(function(q){return Y.cells.filter(function(x){return x.g===q}).length+" "+q}).join(" and ")+" animals";
 var rep="The experimental unit was the animal or donor. The data comprised "+Y.N+" rows"+(c.s!==""?" from "+Y.nFields+" images":"")+" of "+cnt+". The intraclass correlation of "+TAB.H[c.y]+sc+" was "+vc.icc.toFixed(2)+" for animals"+(c.s!==""?" and "+vc.iccf.toFixed(2)+" for images":"")+". Values were averaged within images and then within animals"+(Y.layout==="within"?" and conditions, and compared with a paired t-test":", and the animal means were compared with Welch's t-test")+". The difference ("+g[1]+" − "+g[0]+") was "+num(un.diff)+" (95% CI "+num(un.lo)+" to "+num(un.hi)+"; t("+(Math.abs(un.df-Math.round(un.df))<1e-6?Math.round(un.df):un.df.toFixed(1))+") = "+un.t.toFixed(2)+", p = "+pv(un.p)+")."+(Y.perm?" The exact "+(Y.layout==="within"?"sign-flip":"permutation")+" test gave p = "+pv(Y.perm.p)+".":"")+(PR.row?" A two-sample test that treats rows as independent would have a predicted false-positive rate of "+pct(PR.row.fpr)+" in this design (90% uncertainty interval of this model-based rate "+pct(PR.row.lo)+"–"+pct(PR.row.hi)+"; hierscope).":"");
 var upg=Y.layout==="within"?Y.diffs.length:Math.min.apply(null,g.map(function(q){return Y.cells.filter(function(x){return x.g===q}).length})),
  tl=Y.layout==="within"?"paired t-test on animal means":"Welch t-test on animal means",scl=c.exposure!==""?" of count/exposure rates":tr==="log"?" of log(y)":tr==="log1p"?" of log(1 + count)":"",
  head=REC&&F.unitPrimary(REC.kind,Y.layout==="within",upg,c.exposure!=="")?"Recommended unit-level analysis: "+tl+scl:"Analysis with the animal as the unit: "+tl+scl,
  why=REC?"<p class='mut' style='margin:0'>The values look like "+KIND[REC.kind].what+(tr==="id"?"; they are analysed as measured.":"; they are analysed"+scl.replace(" of"," as")+".")+" Choose another scale on the left to override.</p>":"",
  notes=REC?recNotes(REC.kind,Y,upg):[];
 var rawKind=REC?REC.kind:inferKind(D.map(function(r){return num2(r[c.y])}),TAB.H[c.y]),scope=F.recommendationScope(rawKind,Y.layout==="within",upg,2,c.exposure!=="");
 notes.unshift("Scope: "+scope.status+". "+scope.reasons.join("; "));
 if(c.exposure!=="")notes.push("Rate estimand: count/exposure per row, averaged within images then equally across images per animal. Offset GLMM alternatives estimate conditional rate ratios. Exposure supplied: count comparisons are not primary.");
 if(PR._mwNote)notes.push(PR._mwNote);
 if(REC&&REC.whole)notes.unshift("The values are whole numbers but were treated as a measurement, not a count (column name or values of 1000 and more, e.g. a volume in voxels). If they are counts, choose log(1 + x) on the left.");
 var CN={row:"t-test on rows",mw:"Mann-Whitney on rows",field:"t-test on subunit means",lmm:"LMM without unit x group",unit:Y.layout==="within"?"paired t-test on units":"t-test on units"},
  calNote="Measured accuracy of these predictions when the shares are estimated: "+rw.map(function(x){var m=F.measuredAccuracy(CN[x[0]],upg,Y.layout,rawKind,c.exposure!=="");return m?x[1]+", "+m.replace("calibration study: ","").replace(/\bunits\b/g,"animals"):""}).filter(Boolean).join(". ")+" (hierscope calibration study).";
 var result='<div class="panel result"><h2>'+esc(head)+'</h2><p class="big">p = '+pv(un.p)+'</p><p style="margin:0">Difference '+esc(g[1])+' − '+esc(g[0])+' = <b>'+num(un.diff)+'</b>'+scl+' (95% CI '+num(un.lo)+' to '+num(un.hi)+'), '+esc(cnt)+'.</p>'+why+(notes.length?'<ul>'+notes.map(function(x){return"<li>"+esc(x)+"</li>"}).join("")+'</ul>':"")+'</div>';
 $("dout").innerHTML=result+'<div class="panel"><h2>Design found</h2><p>'+Y.N+" rows, "+(c.s!==""?Y.nFields+" images, ":"")+esc(cnt)+". The groups vary <b>"+(Y.layout==="within"?"within":"between")+"</b> animals."+(drop?" "+drop+" rows without a usable value were left out.":"")+(Y.mixed?" Some animals have only one condition; the paired test leaves them out.":"")+'</p><div class="scroll"><table style="max-width:520px"><thead><tr><th>Source of variation</th><th class="n">SD</th><th class="n">Share</th></tr></thead><tbody>'+[["Between animals",vc.vu],["Condition effect between animals",vc.vug],["Between images",vc.vs],["Within images",vc.ve]].filter(function(x,i){return(i!==1||Y.layout==="within")&&(i!==2||c.s!=="")}).map(function(x){return"<tr><td>"+x[0]+"</td><td class='n'>"+num(Math.sqrt(x[1]))+"</td><td class='n'>"+pct(x[1]/vc.total)+'</td></tr>'}).join("")+'</tbody></table></div><p class="mut" style="margin-bottom:0">Estimated from '+Y.nUnits+" animals; with fewer than about 15, these shares are imprecise.</p></div>"+'<div class="panel"><h2>Tests</h2><div class="scroll">'+tab+'</div><p class="say" style="margin-top:14px">'+note+'</p><p class="mut" style="margin-bottom:0">'+(PR._exact?"The predicted error uses the estimated shares of variance and the actual numbers of images per animal and cells per image, as the hierscope Python package does (same values to rounding).":"The predicted error uses the estimated shares of variance and typical numbers of images and cells, as if the design were balanced; when the groups vary within animals and the numbers differ, the hierscope Python package, which uses the actual numbers, can give somewhat different values.")+' The 90% range carries the uncertainty of the shares, which are estimated from few animals (generalized pivotal quantities). '+calNote+(T.mw&&PR._estRank?" For the Mann–Whitney row the shares are estimated from rank-normal (van der Waerden) scores of all rows (animal share "+pct(PR._estRank.vu)+(c.s!==""?", image share "+pct(PR._estRank.vs):"")+"), so its prediction does not change under any increasing transformation of the values, as the test itself does not. The ranks take care of the shape of the distribution; the formula still assumes that cells of the same animal and image are correlated as they would be under a normal model.":"")+'</p></div><div class="panel"><h2>'+esc(TAB.H[c.y])+sc+'</h2>'+plot(Y)+'</div><div class="panel"><h2>Methods and results paragraph</h2><pre id="rep"></pre><div class="btns"><button class="btn" id="copy">Copy text</button><button class="btn" id="saverep">Save report</button></div></div>'+'<div class="panel"><h2>Run the same analysis in R or Python</h2><div class="seg" role="radiogroup" aria-label="Language"><label><input type="radio" name="lang" value="r" checked>R</label><label><input type="radio" name="lang" value="py">Python (hierscope)</label></div><pre id="code" style="margin-top:10px;font:13px/1.45 ui-monospace,Menlo,Consolas,monospace"></pre><div class="btns"><button class="btn" id="copycode">Copy code</button></div></div>';
 LAST={sep:TAB.sep,rep:rep,c:c,tr:tr,Y:Y,H:TAB.H,name:TAB.name||"table.csv"};
 var setcode=function(){$("code").textContent=code(document.querySelector('input[name=lang]:checked').value)};setcode();
 [].forEach.call(document.querySelectorAll('input[name=lang]'),function(r){r.onchange=setcode});
 $("copycode").onclick=function(){copyText($("code").textContent,this,$("code"))};
 $("saverep").onclick=function(){save("hierscope_report.html",reportHTML(),"text/html")};
 $("rep").textContent=rep;$("copy").onclick=function(){var b=this;(navigator.clipboard?navigator.clipboard.writeText(rep):Promise.reject()).then(function(){b.textContent="Copied"},function(){var s=getSelection();s.selectAllChildren($("rep"));b.textContent="Text selected, press Ctrl or Cmd + C"})};
 var box=$("pl"),tip=box.querySelector(".tip");box.onpointermove=function(e){var t=e.target.getAttribute&&e.target.getAttribute("data-t");tip.hidden=!t;if(t){tip.textContent=t;var r=box.getBoundingClientRect();tip.style.left=Math.max(0,Math.min(e.clientX-r.left+12,r.width-tip.offsetWidth))+"px";tip.style.top=Math.max(0,e.clientY-r.top-36)+"px"}};box.onpointerleave=function(){tip.hidden=true};
}
/* ---- v3: code export, saving, drag and drop, hooks for the macOS app ---- */
var LAST=null,NATIVE=!!(window.webkit&&window.webkit.messageHandlers&&window.webkit.messageHandlers.hierscope);
function rq(s){return"`"+String(s).replace(/`/g,"")+"`"}
function pq(s){return JSON.stringify(String(s))}
function code(lang){
 if(!LAST)return"";var H=LAST.H,c=LAST.c,y=H[c.y],g=H[c.g],u=H[c.u],s=c.s===""?null:H[c.s],w=LAST.Y.layout==="within",tr=LAST.tr,f=LAST.name;
 if(lang==="r"){
  var miss="c("+MISSING.map(pq).join(", ")+")",lab=[u,g].concat(s?[s]:[]).map(pq).join(", "),o="# hierscope "+VERSION+": analysis with the animal or donor as the experimental unit\nlibrary(lmerTest)\nd <- read.csv("+pq(f)+(LAST.sep===","?"":", sep = "+pq(LAST.sep))+", check.names = FALSE, colClasses = \"character\", fileEncoding = \"UTF-8-BOM\")\nnames(d) <- trimws(names(d))\n";
  o+="# rows without a label or without a usable value are left out, as in the browser application\nd[] <- lapply(d, function(x) { x <- trimws(x); x[x %in% "+miss+"] <- NA; x })\n";
  o+="v <- suppressWarnings(as.numeric(d[["+pq(y)+"]]))"+(c.exposure!==""?" / as.numeric(d[["+pq(H[c.exposure])+"]])":"")+"\nd$y <- "+(tr==="id"?"v":tr==="log"?"log(ifelse(v > 0, v, NA))":"log1p(ifelse(v >= 0, v, NA))")+"\n";
  o+="d <- d[is.finite(d$y) & complete.cases(d[c("+lab+")]), ]\nd[["+pq(g)+"]] <- factor(d[["+pq(g)+"]], levels = c("+LAST.Y.groups.map(pq).join(", ")+"))\n";
  o+="# 1. average rows"+(s?" within images, then images":"")+" within animals\n";
  if(s)o+="img <- aggregate(y ~ "+rq(u)+" + "+rq(g)+" + "+rq(s)+", data = d, FUN = mean)\nani <- aggregate(y ~ "+rq(u)+" + "+rq(g)+", data = img, FUN = mean)\n";else o+="ani <- aggregate(y ~ "+rq(u)+" + "+rq(g)+", data = d, FUN = mean)\n";
  if(w)o+="w <- reshape(ani, idvar = "+pq(u)+", timevar = "+pq(g)+", direction = \"wide\")\nt.test(w[["+pq("y."+LAST.Y.groups[1])+"]], w[["+pq("y."+LAST.Y.groups[0])+"]], paired = TRUE)   # paired t-test on animal means\n";
  else {
   // Welch subtracts its second argument from its first. Keep the reference level first for lmer.
   var byGroup="ani[["+pq(g)+"]]";
   o+="t.test(ani$y["+byGroup+" == "+pq(LAST.Y.groups[1])+"], ani$y["+byGroup+" == "+pq(LAST.Y.groups[0])+"])  # Welch t-test on animal means, second group minus first\n";
  }
  o+="# 2. mixed model with the complete random-effect structure (Satterthwaite df)\n";
  var re="(1 | "+rq(u)+")"+(w?" + (1 | "+rq(u)+":"+rq(g)+")":"")+(s?" + (1 | "+rq(u)+":"+(w?rq(g)+":":"")+rq(s)+")":"");
  o+="m <- lmer(y ~ "+rq(g)+" + "+re+", data = d)\nsummary(m)\n";
  return o}
 var t=tr==="id"?"":tr==="log"?", transform=np.log":", transform=np.log1p",p="# hierscope "+VERSION+" (pip install hierscope; R is needed for fit())\nimport numpy as np\nimport pandas as pd\nfrom hierscope import Design, audit, predict_error_rates, icc_interval\nfrom hierscope.stats import unit_level_test, fit\n\ndf = pd.read_csv("+pq(f)+(LAST.sep===","?"":", sep="+pq(LAST.sep))+", dtype=str, keep_default_na=False)\ndf.columns = df.columns.str.strip()\n# labels that mean \"no value\", as in the browser application; rows without a label or a usable value are left out\ndf = df.apply(lambda x: x.str.strip()).replace(["+MISSING.map(pq).join(", ")+"], np.nan)\n";
 [y].concat(c.exposure!==""?[H[c.exposure]]:[]).forEach(function(k){p+="df["+pq(k)+"] = pd.to_numeric(df["+pq(k)+"], errors=\"coerce\")\n"});
 if(c.exposure!=="")p+="df["+pq(y)+"] = df["+pq(y)+"] / df["+pq(H[c.exposure])+"]  # row rates; unit means below\n";
 if(tr!=="id")p+="df[\"y\"] = np."+(tr==="log"?"log":"log1p")+"(df["+pq(y)+"].where(df["+pq(y)+"] "+(tr==="log"?">":">=")+" 0))\n";
 var yy=tr==="id"?pq(y):"\"y\"";
 p+="d = Design(unit="+pq(u)+", group="+pq(g)+(s?", subunit="+pq(s):"")+")\n\nprint(audit(df, d, "+yy+"))                 # variance shares, design effect\nprint(predict_error_rates(df, d, "+yy+"))   # error rate of each analysis, 90% interval\nprint(icc_interval(df, d, "+yy+"))          # ICC with a 95% interval\nprint(unit_level_test(df, d, "+yy+"))       # "+(w?"paired":"Welch")+" t-test on animal means\nprint(fit(df, d, "+yy+"))                   # mixed model, complete random effects (R)\n";
 return p}
function copyText(t,b,el){(navigator.clipboard?navigator.clipboard.writeText(t):Promise.reject()).then(function(){b.textContent="Copied"},function(){var s=getSelection();s.selectAllChildren(el);b.textContent="Text selected, press Cmd or Ctrl + C"})}
function save(name,content,type){
 if(NATIVE){window.webkit.messageHandlers.hierscope.postMessage({type:"save",name:name,content:content});return}
 var a=document.createElement("a");a.href=URL.createObjectURL(new Blob([content],{type:type}));a.download=name;document.body.appendChild(a);a.click();setTimeout(function(){URL.revokeObjectURL(a.href);a.remove()},500)}
function reportHTML(){
 var css=[].map.call(document.querySelectorAll("style"),function(s){return s.textContent}).join("\n"),body=$("dout").cloneNode(true);
 [].forEach.call(body.querySelectorAll(".btns,.seg,.tip"),function(e){e.remove()});
 var pre=body.querySelector("#code");if(pre)pre.textContent=$("code").textContent;
 return"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>hierscope report</title><style>"+css+"\nbody{padding:20px 0}</style></head><body><main class=\"wrap\"><h1>hierscope report</h1><p class=\"lead\">"+esc(LAST?LAST.name:"")+" · "+new Date().toISOString().slice(0,10)+" · hierscope "+VERSION+"</p><div class=\"stack\">"+body.innerHTML+"</div></main></body></html>"}
/* drag and drop of a table anywhere on the page */
function readFile(f){
 if(!f)return;
 var version=++readVersion;
 attempted=false;clearResult();TAB=null;$("map").hidden=true;$("txt").value="";$("derr").textContent="";
 if(f.size>50e6){$("derr").textContent="The file is larger than 50 MB.";return}
 f.text().then(function(t){if(version===readVersion)openTable(t,f.name)},
               function(){if(version===readVersion)$("derr").textContent="The file could not be read."})
}
function openTable(t,name){show($("t-data"));load(t);if(TAB)TAB.name=name||"table.csv";if(!$("map").hidden)run()}
document.addEventListener("dragover",function(e){e.preventDefault();document.body.classList.add("drop")});
document.addEventListener("dragleave",function(e){if(e.target===document.documentElement||!e.relatedTarget)document.body.classList.remove("drop")});
document.addEventListener("drop",function(e){e.preventDefault();document.body.classList.remove("drop");var f=e.dataTransfer&&e.dataTransfer.files&&e.dataTransfer.files[0];readFile(f)});
/* hooks for the macOS app (and for scripting) */
window.hierscope={version:VERSION,openTable:openTable,reportHTML:function(){return LAST?reportHTML():null},showTab:function(id){var t=$("t-"+id);if(t)show(t)},hasResult:function(){return!!LAST}};
if(NATIVE)document.documentElement.classList.add("native");
if($("ver"))$("ver").textContent=VERSION;
df.addEventListener("submit",function(e){e.preventDefault();run()});df.addEventListener("change",function(e){if(/^(y|g|u|s|tr|exposure)$/.test(e.target.name)&&attempted)run()});
})();
