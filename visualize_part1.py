"""Optional Part I experiment: visualize saved frame-to-reference homographies.
Place in PART1/ (beside CODE/). Run: python visualize_part1.py
Does not modify the official outputs or estimate new homographies.
"""
from pathlib import Path
import argparse
import csv
import re
import sys
import os
import numpy as np
import cv2
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'CODE'))
import part1


def read_image(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f'Cannot read {path}')
    return im


def write_image(path, im):
    if not cv2.imwrite(str(path), im):
        raise OSError(f'Cannot write {path}')


def project(H, pts):
    z = np.column_stack((pts, np.ones(len(pts)))) @ H.T
    if np.any(np.abs(z[:, 2]) < 1e-10):
        raise ValueError('Projection at infinity')
    return z[:, :2] / z[:, 2, None]


def corners(im, H):
    h, w = im.shape[:2]
    pts = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=float)
    den = np.column_stack((pts, np.ones(4))) @ H[2]
    if np.min(den) <= 0 <= np.max(den):
        raise ValueError('Homography has a pole inside the image; inspect alignment before stitching.')
    return project(H, pts)


def accumulate(im, M, accum, weights, feather):
    """Manual inverse mapping and bilinear interpolation; process rows in tiles."""
    inv = np.linalg.inv(M)
    h, w = im.shape[:2]
    H, W = weights.shape
    c = corners(im, M)
    x0 = max(0, int(np.floor(c[:, 0].min())))
    x1 = min(W, int(np.ceil(c[:, 0].max())) + 1)
    y0 = max(0, int(np.floor(c[:, 1].min())))
    y1 = min(H, int(np.ceil(c[:, 1].max())) + 1)
    for start in range(y0, y1, 128):
        end = min(start+128, y1)
        yy, xx = np.mgrid[start:end, x0:x1]
        den = inv[2,0]*xx + inv[2,1]*yy + inv[2,2]
        with np.errstate(divide='ignore', invalid='ignore'):
            x = (inv[0,0]*xx + inv[0,1]*yy + inv[0,2]) / den
            y = (inv[1,0]*xx + inv[1,1]*yy + inv[1,2]) / den
        valid = np.isfinite(x) & np.isfinite(y) & (x>=0) & (x<=w-1) & (y>=0) & (y<=h-1)
        if not np.any(valid):
            continue
        x, y = x[valid], y[valid]
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        jx, jy = np.minimum(ix+1,w-1), np.minimum(iy+1,h-1)
        dx, dy = (x-ix)[:,None], (y-iy)[:,None]
        rgb = ((1-dx)*(1-dy)*im[iy,ix] + dx*(1-dy)*im[iy,jx]
               + (1-dx)*dy*im[jy,ix] + dx*dy*im[jy,jx])
        if feather:
            wt = np.clip(np.minimum.reduce([x, y, w-1-x, h-1-y])+1, 1, max(1, .08*min(w,h)))
        else:
            wt = np.ones(len(x))
        accum[start:end,x0:x1][valid] += (rgb*wt[:,None]).astype(np.float32)
        weights[start:end,x0:x1][valid] += wt.astype(np.float32)


def render(accum, weights):
    np.divide(accum, np.maximum(weights,1e-12)[...,None], out=accum)
    return np.clip(accum,0,255).astype(np.uint8)


def resize_display(im, max_side=950):
    h,w=im.shape[:2]
    s=min(1., max_side/max(h,w))
    result=cv2.resize(im,(max(1,round(w*s)),max(1,round(h*s))), interpolation=cv2.INTER_AREA) if s<1 else im.copy()
    return result, np.array([result.shape[1]/w,result.shape[0]/h])


def match_plot(frame, ref, x, y, mask=None, show_outliers=False):
    a, sa=resize_display(frame); b, sb=resize_display(ref)
    h=max(a.shape[0],b.shape[0]); w=a.shape[1]+b.shape[1]
    canvas=np.zeros((h,w,3), np.uint8)
    canvas[:a.shape[0],:a.shape[1]]=a; canvas[:b.shape[0],a.shape[1]:]=b
    if show_outliers and mask is not None:
        # Draw rejected matches first, then accepted matches on top.
        indices = np.r_[np.flatnonzero(~mask), np.flatnonzero(mask)]
    else:
        indices = np.arange(len(x)) if mask is None else np.flatnonzero(mask)
    for i in indices:
        p=tuple(np.rint(x[i]*sa).astype(int)); q=tuple(np.rint(y[i]*sb+[a.shape[1],0]).astype(int))
        col=(30,215,255) if mask is None else ((0,255,0) if mask[i] else (0,0,255))
        cv2.line(canvas,p,q,col,1,cv2.LINE_AA)
        cv2.circle(canvas,p,2,col,-1); cv2.circle(canvas,q,2,col,-1)
    return canvas


def make_dashboard(pairs, pano, outlines):
    """Two match panels per row, then both panorama panels in one image."""
    width = 2560
    margin, gap = 28, 22
    cell_w = (width - 2*margin - gap)//2
    match_h, pano_h, header_h = 530, 560, 118
    nrows = max(1, (len(pairs)+1)//2)
    height = header_h + nrows*(match_h+gap) + pano_h + margin
    canvas = np.full((height,width,3), (246,247,249), dtype=np.uint8)
    ink = (35,39,45)
    def text(label, x, y, scale=.8, color=ink, thickness=2):
        cv2.putText(canvas,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)
    text('PART I | Homography estimation and panorama',margin,46,1.30,thickness=3)
    text('Frame (left) vs reference (right) | Final saved H, 3 px reprojection threshold',margin,86,.75)
    lx=width-570
    cv2.line(canvas,(lx,80),(lx+50,80),(0,160,0),5,cv2.LINE_AA)
    text('Inliers',lx+62,88,.75)
    cv2.line(canvas,(lx+230,80),(lx+280,80),(0,0,230),5,cv2.LINE_AA)
    text('Outliers',lx+292,88,.75)
    def panel(img, title, subtitle, x, y, ph):
        cv2.rectangle(canvas,(x,y),(x+cell_w-1,y+ph-1),(255,255,255),-1)
        cv2.rectangle(canvas,(x,y),(x+cell_w-1,y+ph-1),(210,215,221),2)
        text(title,x+18,y+32,.92,thickness=2)
        text(subtitle,x+18,y+61,.63)
        ih,iw=img.shape[:2]
        aw,ah=cell_w-36,ph-82
        f=min(aw/iw,ah/ih)
        rw,rh=max(1,round(iw*f)),max(1,round(ih*f))
        resized=cv2.resize(img,(rw,rh),interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_LINEAR)
        xx=x+(cell_w-rw)//2; yy=y+70+(ah-rh)//2
        canvas[yy:yy+rh,xx:xx+rw]=resized
    for i,(n,im,nmatch,nin,med) in enumerate(pairs):
        subtitle=f'Matches: {nmatch} | Inliers: {nin} | Outliers: {nmatch-nin}'
        if nin: subtitle+=f' | Median: {med:.3f} px'
        panel(im,f'Frame {n} vs reference',subtitle,margin+(i%2)*(cell_w+gap),header_h+(i//2)*(match_h+gap),match_h)
    if not pairs:
        text('No non-reference frames to compare.',margin+20,header_h+60)
    bottom=header_h+nrows*(match_h+gap)
    panel(pano,'Final panorama','Inverse mapping + bilinear interpolation + feather blending',margin,bottom,pano_h)
    panel(outlines,'Panorama with footprints','Projected image boundaries and frame IDs',margin+cell_w+gap,bottom,pano_h)
    return canvas


def show_dashboard(dashboard):
    """Show a single resizable window when a local GUI is available."""
    if sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        print('No graphical display available; open figures/part1_summary.png instead.')
        return
    max_w, max_h = 1400, 850
    try:
        import tkinter as tk
        root=tk.Tk(); root.withdraw()
        max_w=int(root.winfo_screenwidth()*.92)
        max_h=int(root.winfo_screenheight()*.85)
        root.destroy()
    except Exception:
        pass
    h,w=dashboard.shape[:2]
    scale=min(1.,max_w/w,max_h/h)
    title='Part I - Results (press any key to close)'
    try:
        cv2.namedWindow(title,cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow(title,dashboard)
        cv2.resizeWindow(title,max(1,round(w*scale)),max(1,round(h*scale)))
        print('Summary window opened. Press any key in the window or close it to exit.',flush=True)
        while True:
            if cv2.waitKey(100)>=0:
                break
            if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                break
    except cv2.error as error:
        print(f'Could not display the GUI: {error}. Open figures/part1_summary.png instead.')
    finally:
        try: cv2.destroyAllWindows()
        except cv2.error: pass


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--max-side',type=int,default=3000,help='Maximum panorama side in pixels (visualization only)')
    ap.add_argument('--no-show',action='store_true',help='Save all figures without opening a GUI window')
    args=ap.parse_args()
    if args.max_side<100: ap.error('--max-side must be >=100')
    ref=read_image(ROOT/'reference/templateimg.jpg')
    ref_features=part1.load_features(ROOT/'features/templateimg.mat')
    frames=[]
    for p in sorted((ROOT/'images').glob('*.jpg')):
        m=re.fullmatch(r'.+_(\d{4})\.jpg',p.name)
        if not m: continue
        n=m.group(1)
        H=np.asarray(loadmat(ROOT/'output'/f'homography_{n}.mat')['H'],dtype=float)
        if H.shape!=(3,3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H)!=3:
            raise ValueError(f'Invalid H for {n}')
        im=read_image(p)
        frames.append((n,p,H,corners(im,H)))
    if not frames: raise ValueError('No sequence images found')
    if len({x[0] for x in frames})!=len(frames): raise ValueError('Duplicate frame IDs')
    bounds=np.vstack([f[3] for f in frames]+[corners(ref,np.eye(3))])
    lower=np.floor(bounds.min(axis=0)); upper=np.ceil(bounds.max(axis=0))
    span=upper-lower+1
    scale=min(1., (args.max_side-1)/max(span))
    w,h=np.ceil(span*scale).astype(int)
    M=np.array([[scale,0,-lower[0]*scale],[0,scale,-lower[1]*scale],[0,0,1.]])
    figures=ROOT/'figures'; figures.mkdir(exist_ok=True)
    for old in list(figures.glob('matches_*.png')) + list(figures.glob('inliers_*.png')):
        try:
            old.unlink()
        except OSError:
            pass
    accum=np.zeros((h,w,3),np.float32); weights=np.zeros((h,w),np.float32)
    rows=[]
    pairs=[]
    for n,p,H,_ in frames:
        im=read_image(p)
        accumulate(im,M@H,accum,weights,True)
        f=part1.load_features(ROOT/'features'/f'{p.stem}.mat')
        if all(np.array_equal(a,b) for a,b in zip(f,ref_features)) and np.allclose(H,np.eye(3)):
            rows.append([n,len(f[0]),'reference','','','',''])
            continue
        matches=part1.match_descriptors(f[1],ref_features[1])
        x=np.array([f[0][m.first] for m in matches],dtype=float).reshape(-1,2)
        y=np.array([ref_features[0][m.second] for m in matches],dtype=float).reshape(-1,2)
        e=part1.reprojection_errors(H,x,y)
        mask=e<=part1.THRESHOLD_PIXELS
        count=int(mask.sum()); ratio=100*count/len(matches) if matches else 0
        median=float(np.median(e[mask])) if count else ''
        rmse=float(np.sqrt(np.mean(e[mask]**2))) if count else ''
        rows.append([n,len(f[0]),len(matches),count,ratio,median,rmse])
        pair_image=match_plot(im,ref,x,y,mask,show_outliers=True)
        write_image(figures/f'ransac_matches_{n}.png',pair_image)
        pairs.append((n,pair_image,len(matches),count,median))
        print(f'{n}: {len(matches)} direct matches; {count} inliers under saved H')
    pano=render(accum,weights)
    write_image(figures/'panorama.jpg',pano)
    # Draw projected outlines on the panorama, without changing its coordinates.
    outlines=pano.copy()
    colors=[(0,215,255),(255,180,0),(70,230,70),(220,80,200),(70,100,255)]
    for i,(n,p,H,c) in enumerate(frames):
        pts=np.rint(project(M,c)).astype(np.int32)
        cv2.polylines(outlines,[pts],True,colors[i%len(colors)],2,cv2.LINE_AA)
        anchor=tuple(np.clip(pts.mean(axis=0),[0,20],[w-1,h-1]).astype(int))
        cv2.putText(outlines,n,anchor,cv2.FONT_HERSHEY_SIMPLEX,.8,colors[i%len(colors)],2,cv2.LINE_AA)
    write_image(figures/'panorama_footprints.jpg',outlines)
    with (figures/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['frame','keypoints','direct_matches','inliers_under_saved_H','inlier_percent','median_inlier_px','rmse_inlier_px']); writer.writerows(rows)
    print(f'Panorama: {w} x {h}, visualization scale {scale:.5f}')
    dashboard=make_dashboard(pairs,pano,outlines)
    write_image(figures/'part1_summary.png',dashboard)
    print('Saved files: ransac_matches_*.png, panorama.jpg, panorama_footprints.jpg, part1_summary.png, metrics.csv')
    print(f'Saved results to {figures}')
    if not args.no_show:
        show_dashboard(dashboard)


if __name__=='__main__':
    main()
