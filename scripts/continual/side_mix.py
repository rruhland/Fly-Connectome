"""CL1792. Look for the measured color mass of a moving ball against the resting desk."""
import numpy as np


def calibration(views):
    colors = []
    radii = []
    frames = []
    for image,mark in views[:5]:
        x,y,r = mark
        x,y,k = round(x),round(y),round(.45*r)
        colors.append(np.median(image[y-k:y+k+1,x-k:x+k+1].reshape(-1,3),axis=0))
        radii.append(r)
        frames.append(image)
    return (np.median(colors,axis=0).astype(np.float32),float(np.median(radii)),
            np.median(np.stack(frames),axis=0).astype(np.float32))


def predict(previous, stamp, r):
    if len(previous)<2:
        return
    (a,u),(b,v) = previous[-2:]
    if not (.012<=b-a<=.085 and 0.<stamp-b<=.115 and v[1]-u[1]>.35*r):
        return
    x,y = np.asarray(v[:2])+(np.subtract(v[:2],u[:2]))*((stamp-b)/(b-a))
    y += 9.81*r/.020*.5*(stamp-a)*(stamp-b)
    return np.array([x,y])


def locate(image, setup, forecast, role='learn'):
    import cv2
    color,r,base = setup
    if role=='color':
        color = np.array([0.,165.,255.],np.float32)
    x,y = forecast
    x0,x1 = max(0,round(x-3*r)),min(image.shape[1],round(x+3*r))
    y0,y1 = max(0,round(y-5*r)),min(image.shape[0],round(y+5*r))
    if x1-x0<r or y1-y0<r:
        return
    bg = base[y0:y1,x0:x1]
    if role=='flat':
        bg = np.full_like(bg,np.mean(bg))
    line = color-bg
    diff = image[y0:y1,x0:x1]-bg
    norm = (line*line).sum(2)
    fill = np.clip((line*diff).sum(2)/np.maximum(norm,1.),0.,1.)
    error = np.linalg.norm(diff-fill[:,:,None]*line,axis=2)
    mask = (norm>3600.) & (error<32.) & (fill>.14)
    count,label,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    result = []
    for i in range(1,count):
        if stats[i,4]<r*r:
            continue
        ys,xs = np.where(label==i)
        w = fill[ys,xs].astype(float)
        area = w.sum()/(np.pi*r*r)
        if not .5<area<1.5:
            continue
        w /= w.sum()
        u,v = w@xs,w@ys
        spread = float(np.sqrt(max(0.,12*w@((ys-v)**2-(xs-u)**2)))/r)
        center = [float(u+x0),float(v+y0)]
        delta = float(np.linalg.norm(np.subtract(forecast,center))/r)
        if spread>=1.1 and delta<=1.:
            result.append(dict(delta=delta,center=center,area=float(area),spread=spread))
    if len(result)==1:
        return result[0]
