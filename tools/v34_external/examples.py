"""One predetermined example across methods, rendered with the same display policy."""
import argparse
from pathlib import Path
import json
import numpy as np
import cv2
from .models import METHODS

def draw(out, dest, method, fixed):
    with np.load(out / method / 'case.npz', allow_pickle=False) as case:
        if str(case['path']) != fixed:
            raise ValueError(method)
        a,b,H,x,y,c = [case[k] for k in ('a','b','H','x','y','c')]
    order = np.argsort(-c,kind='stable')[:4096]
    x,y = x[order],y[order]
    projected = np.column_stack([x, np.ones(len(x))]) @ H.T
    ok = np.abs(projected[:,2]) > 1e-10
    ok[ok] = np.linalg.norm(projected[ok,:2] / projected[ok,2:] - y[ok],axis=1) <= 5
    n = int(ok.sum())
    row = json.loads((out / method / 'pairs.json').read_text())[fixed]
    if n != row[2]:
        raise ValueError(f"{method} inconsistent NCM {n} vs {row[2]}")
    canvas = cv2.cvtColor(np.column_stack([a,b]),cv2.COLOR_GRAY2BGR)
    canvas = cv2.resize(canvas,None,fx=2,fy=2)
    shown=min(120,len(ok))
    layer=canvas.copy()
    for i in range(shown):
        left = tuple(np.rint(x[i]*2).astype(int))
        right = tuple(np.rint((y[i]+[512,0])*2).astype(int))
        color = (104,225,60) if ok[i] else (42,42,252)
        cv2.line(layer,left,right,color,1,cv2.LINE_AA)
        for p in (left,right):
            cv2.circle(layer,p,4,color,-1,cv2.LINE_AA)
    canvas=cv2.addWeighted(canvas,.18,layer,.82,0)
    canvas=cv2.copyMakeBorder(canvas,90,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
    label = "D13 (F6)" if method=="D13" else method
    title = f"{label}     NCM {n} / {len(ok)}     Pre {100*row[1]:.2f}%     RMSE {row[-1]:.2f} px"
    cv2.putText(canvas,title,(18,39),cv2.FONT_HERSHEY_SIMPLEX,1.15,(30,30,30),2,cv2.LINE_AA)
    cv2.putText(canvas,f"Top {shown} shown by confidence. Green: error <= 5 px. Red: error > 5 px. Scores use all evaluated points.",
                (18,75),cv2.FONT_HERSHEY_SIMPLEX,.83,(55,55,55),2,cv2.LINE_AA)
    if not cv2.imwrite(str(dest/f"{method}.png"),canvas):
        raise IOError(dest)
    return a,b

def render(out,dest,fixed):
    dest.mkdir(exist_ok=True,parents=True)
    for method in METHODS:
        a,b=draw(out,dest,method,fixed)
    cv2.imwrite(str(dest/'00_reference.png'),a)
    cv2.imwrite(str(dest/'00_target.png'),b)
    (dest/'说明.txt').write_text(
        f"图对 {fixed}\n从昼夜场景挑选 D13 F6 有至少 20 个正确点，Pre 超过 80%，且 Pre 与 NCM 均优于 M01 F6 的图对。"
        "按 Pre 增益排序取中位图对，在各公开方法全量评测之前选定。示例用于说明局部表现，不能代替全量评测。"
        "\n所有方法最多显示置信度最高的 120 条连线。绿色为误差不超过 5 像素，红色为其余匹配。"
        "指标按最多 4096 点计算，少于 20 个正确点按失败记 RMSE 10 像素。\n",encoding='utf8')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('pair')
    args=parser.parse_args()
    render(args.output,args.destination,args.pair)
