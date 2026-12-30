"""Offline example for the FINEST shape solver. Synthetic contour coordinates only."""
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parents[1]
from tools.vision import shape_fit as geo

def sample(poly):
    a = np.array(poly)
    return np.concatenate([np.linspace(p, q, 32, endpoint=False) for p, q in zip(a, np.roll(a,-1,0))])

def shape(n):
    if n == 0:
        a = np.linspace(0, np.pi * 2, 160, endpoint=False)
        return 8 * np.c_[np.cos(a), np.sin(a)]
    a = np.pi / n + np.arange(n) * 2 * np.pi / n
    return sample(9 * np.c_[np.cos(a), np.sin(a)])

def capsule():
    t = np.linspace(-np.pi/2, np.pi/2, 50)
    arc = [7,0] + 3 * np.c_[np.cos(t), np.sin(t)]
    return np.vstack([arc,-arc])

# Repeat the comparison in polygon() to expose each loser's error too.
def scores(a):
    q = a - geo.centroid(a)
    theta = np.arctan2(q[:,1], q[:,0])
    r = np.linalg.norm(q,axis=1)
    result = [(0,float(r.std()))]
    for n in (3,4,5,6,8):
        grid = np.linspace(-np.pi/n,np.pi/n,181)[:-1]
        d = r[:,None] * np.cos(geo.radians_mod(theta[:,None]-grid, 2*np.pi/n))
        result.append((n,float(d.std(axis=0).min())))
    return result

cases = [('方孔',4),('三角孔',3),('五边形孔',5),('八边形孔',8),('圆孔',0),('USB-A',-1),('Type-C',-2),('双脚插座',-3)]
data = []
for label, n in cases:
    if n >= 0:
        shapes = [shape(n)]
    elif n == -1:
        shapes = [sample([[-10,-4],[10,-4],[10,4],[-10,4]])]
    elif n == -2:
        shapes = [capsule()]
    else:
        slot = sample([[-1.2,-4],[1.2,-4],[1.2,4],[-1.2,4]])
        shapes = [slot+[-6,0],slot+[6,0]]
    layers = []
    for noise in (0,.08,.25):
        rng = np.random.default_rng(42)
        a = np.deg2rad(17)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a),np.cos(a)]])
        rings = [p @ R.T + rng.normal(0,noise,p.shape) for p in shapes]
        centers = np.array([geo.centroid(p) for p in rings])
        center = centers.mean(axis=0)
        errors = []
        if n >= 0:
            err, sym, angle, size = geo.polygon(rings[0])
            errors = scores(rings[0])
            assert sym == min(errors, key=lambda x: x[1])[0]
            if noise == 0:
                assert sym == n
            method = "按圆和正多边形比较。把轮廓点向最近边的法向投影，同一条边上的点投影距离应当接近。选距离标准差最小的模型。圆比较的是半径标准差。"
            period = 360/sym if sym else 0
        elif len(rings)==1:
            angle,_ = geo.line_orientation(rings[0])
            sym, period = 2, 180.
            method = "单开口且走连接器分支。最小面积外接矩形的长边给方向。仅靠长轴无法区分 USB-A 的两个极性，图形名称由演示给定。"
        else:
            v = centers[1]-centers[0]
            angle = np.arctan2(v[1],v[0])+np.pi/2
            sym, period = 2, 180.
            method = "分别算两孔质心，中点作为插入基准。孔心连线转 90° 给出槽的长轴方向。"
        layers.append(dict(rings=[x.round(3).tolist() for x in rings], center=center.tolist(), centers=centers.tolist(),
                     errors=errors, sym=sym, angle=float(np.degrees(angle)), period=period, method=method))
    data.append(dict(label=label, layers=layers))
html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FINEST 孔口几何测量</title><style>
*{box-sizing:border-box}body{max-width:1050px;margin:4vh auto;padding:0 24px;background:#f6f8fa;color:#142c40;font:16px/1.65 system-ui,sans-serif}h1{letter-spacing:-1px;font-size:clamp(24px,4vw,38px);margin:6px 0}small{color:#326981;letter-spacing:1px}
nav{display:flex;flex-wrap:wrap;gap:7px;margin:18px 0}button,select{font:inherit;color:#142c40;background:white;border:1px solid #c2d2dd;border-radius:7px;padding:6px 13px;cursor:pointer}button[aria-pressed=true]{background:#123e5c;color:white}main{display:grid;grid-template-columns:1fr 1fr;background:white;border:1px solid #dce5eb;border-radius:16px;padding:22px;gap:28px}svg{display:block;background:#10293e;width:100%;border-radius:10px}h2{font-size:21px;margin:0 0 10px}
.row{display:grid;grid-template-columns:76px 1fr 98px;align-items:center;margin:8px 0;font-size:14px;font-variant-numeric:tabular-nums}.row b{height:7px;border-radius:5px;background:#abc4d5}.row.w{color:#007b66;font-weight:bold}.row.w b{background:#008d76}label{display:block;margin:12px 0}p{margin:10px 0}footer{margin:18px 0;color:#516979;font-size:14px}@media(max-width:720px){main{grid-template-columns:1fr}body{padding:0 12px}main{padding:15px}}
</style><small>FINEST　／　InsertHarness　·　离线几何演示</small><h1>程序怎样从轮廓算出孔心和方向？</h1>
<p>选择一个孔形，再改变轮廓噪声。演示使用合成的平面点，初始旋转 17°。数值由原仿真代码离线计算。</p>
<nav></nav><main><div><svg viewBox="-13 -12 26 24" aria-label="平面上的轮廓、中心与方向"></svg>
<div>浅蓝为孔沿，橙色十字为中心，绿色为估计方向。</div>
<label>轮廓坐标噪声　<select><option>无</option><option>0.08 mm</option><option>0.25 mm</option></select></label></div><div aria-live="polite" id="readout"></div></main>
<footer>这里单独演示轮廓计算。原仿真还要先提取腕部 RGB-D 平面与凹孔，根据开口数量和金色区域选择分支。演示没有模拟颜色分割、遮挡、相机标定或实机接触，不能用来估计实机成功率。多边形的候选还包括六边形，它没有计入八个装配任务。</footer>
<script>
const data=PAYLOAD,nav=document.querySelector('nav'),sel=document.querySelector('select'),svg=document.querySelector('svg'),info=document.querySelector('#readout')
let active=0
data.forEach((x,i)=>{let b=document.createElement('button');b.textContent=x.label;b.onclick=()=>{active=i;draw()};nav.append(b)})
const name=n=>n?n+' 边形':'圆'
function draw(){
 [...nav.children].forEach((b,i)=>b.setAttribute('aria-pressed',i===active))
 let d=data[active].layers[sel.selectedIndex], [x,y]=d.center, a=d.angle*Math.PI/180
 let s='<g transform="scale(1 -1)">'
 for(let i=-12;i<=12;i+=2)s+='<path d="M-13 '+i+'H13 M'+i+' -12V12" stroke="#25445b" stroke-width=".032"/>'
 for (let p of d.rings)s+='<polygon points="'+p.join(' ')+'" stroke="#91d5fc" fill="#4cb8e72b" stroke-width=".12"/>'
 if(d.rings.length==2){s+='<polyline points="'+d.centers.join(' ')+'" fill="none" stroke="#ffbc74" stroke-width=".09" stroke-dasharray=".25 .2"/>';for(let c of d.centers) s+='<circle cx="'+c[0]+'" cy="'+c[1]+'" r=".24" fill="#ffbc74"/>'}
 if(d.sym)s+='<path transform="translate('+x+' '+y+') rotate('+d.angle+')" d="M-10 0H10M9 .45L10 0 9 -.45" stroke="#4ee5bd" stroke-width=".14" fill="none"/>'
 svg.innerHTML=s+'<path transform="translate('+x+' '+y+')" d="M-.6 0H.6 M0 -.6V.6" stroke="#ffbc74" stroke-width=".22"/></g>'
 let out='<h2>'+(d.errors.length?'拟合结果　'+name(d.sym):data[active].label+'　轴向估计')+'</h2><p>孔心坐标　('+x.toFixed(3)+', '+y.toFixed(3)+') mm<br>'+(d.sym?'方向　'+d.angle.toFixed(1)+'°　等价周期 '+d.period.toFixed(1)+'°':'圆孔绕轴旋转任意角度都等价')+'</p><p>'+d.method+'</p>'
 if(d.errors.length){let max=Math.max(...d.errors.map(t=>t[1]));out+='<strong>轮廓拟合误差，越小越好</strong>';for(let [n,e] of d.errors)out+='<div class="row '+(n===d.sym?'w':'')+'"><span>'+name(n)+'</span><b style="width:'+Math.max(2,e*95/max)+'%"></b><span>'+e.toFixed(4)+' mm</span></div>'}
 info.innerHTML=out
}
sel.onchange=draw;draw()
</script></html>"""
(root/"docs/孔形测量演示.html").write_text(html.replace("PAYLOAD", json.dumps(data,ensure_ascii=False,allow_nan=False)), encoding="utf-8")
