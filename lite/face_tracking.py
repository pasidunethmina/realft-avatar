"""Offline v2.2 driving controls. Only the tracking copy receives pixel edits."""
import cv2
import numpy as np


class FaceInput:
    def __init__(self):
        self.box = self.thumb = None
        self.strength = 0.
        self.clahe = cv2.createCLAHE(1.5, (4, 4))

    def prepare(self, rgb, enhance):
        thumb = cv2.resize(rgb, (32, 32))
        cut = self.thumb is not None and cv2.absdiff(thumb, self.thumb).mean() > 55
        self.thumb = thumb
        if cut:
            self.box = None
            self.strength = 0.
        if self.box is None:
            return rgb, cut, 1., 0
        x,y,w,h = self.box
        roi = rgb[y:y+h,x:x+w]
        gray = cv2.cvtColor(cv2.resize(roi, (128,128), interpolation=cv2.INTER_LINEAR),
                            cv2.COLOR_RGB2GRAY)
        mean, contrast = gray.mean(), gray.std()
        sharp = cv2.Laplacian(gray, cv2.CV_32F).var()
        quality = float(np.clip(sharp / 40, .25, 1) * np.clip(contrast / 20, .4, 1))
        if not enhance:
            return rgb, cut, quality, 0
        self.strength = .65*self.strength + .35*np.clip((110-sharp)/90, 0, 1)
        flags = int(self.strength > .12) + 2*int(mean < 65) + 4*int(contrast < 24)
        if sharp > 1600 and mean < 90:
            flags = (flags & ~1) | 8
        if not flags:
            return rgb, cut, quality, 0
        out = rgb.copy()
        patch = roi
        if flags & 8:
            patch = cv2.GaussianBlur(patch, (3,3), .65)
        if flags & 2:
            patch = cv2.LUT(patch, (255*(np.arange(256)/255)**.75).astype('uint8'))
        if flags & 4:
            ycc = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
            ycc[...,0] = self.clahe.apply(ycc[...,0])
            patch = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        if flags & 1:
            gain = .55*self.strength
            patch = cv2.addWeighted(patch, 1+gain, cv2.GaussianBlur(patch,(5,5),1.2), -gain, 0)
        out[y:y+h,x:x+w] = patch
        return out, cut, quality, flags

    def measure(self, result, lips, shape):
        h,w = shape[:2]
        self.box = None
        if result.landmarks is None:
            self.strength = 0.
            return np.zeros(7)
        p = result.landmarks[:,:2] * (w,h)
        lo,hi = p.min(0),p.max(0)
        pad = .2*(hi-lo)
        x,y = np.maximum(lo-pad,0).astype(int)
        u,v = np.minimum(hi+pad,(w,h)).astype(int)
        if min(u-x,v-y) < 16:
            return np.zeros(7)
        self.box = x,y,u-x,v-y
        def d(i,j):
            return np.linalg.norm(p[i]-p[j])
        # Subject left, right. Lip points are pose-normalized by the sender.
        eyes = [d(386,374)/max(d(362,263),1), d(159,145)/max(d(33,133),1)]
        brows = [d(334,386)/max(d(362,263),1), d(105,159)/max(d(33,133),1)]
        if lips is None or not np.isfinite(lips).all():
            return np.zeros(7)
        width = max(lips[16,0]-lips[12,0], .1)
        gap = (lips[18,1]-lips[14,1])/width
        smile = (lips[[14,18],1].mean()-lips[[12,16],1].mean())/width
        return np.array([gap,*eyes,*brows,width,smile])


def refine(blend, pose, face, geometry, quality, cuts, names, fps, smooth=True):
    """Estimate rest per shot and add bounded corrections to reliable observations."""
    b, p = blend.copy(), pose.copy()
    weight = quality * np.clip((45-np.abs(p[:,0]))/20,0,1) * face * (geometry[:,5] > .2)
    jaw = np.zeros(len(b), np.float32)
    edges = np.r_[0,np.flatnonzero(cuts),len(b)]
    for start,end in zip(edges,edges[1:]):
        idx = np.arange(start,end)
        good = idx[weight[idx] > .55]
        if len(good) < 6:
            continue
        g = geometry[idx]
        rest = np.median(geometry[good],axis=0)
        rest[0] = np.clip(np.percentile(geometry[good,0],15),0,.025)
        rest[1:3] = np.percentile(geometry[good,1:3],75,axis=0).clip(.18,.46)
        w = weight[idx]
        opening = np.clip(g[:,0]-rest[0]-.015,0,.4)
        jaw[idx] = w * np.minimum(.09,.75*opening)
        def adjust(name, target, amount):
            j = names.index(name)
            b[idx,j] += w*amount*np.maximum(0,target-b[idx,j])
        for i,side in enumerate(('Left','Right')):
            adjust('eyeBlink'+side, np.clip((.8-g[:,1+i]/rest[1+i])/.7,0,1), .32)
            adjust('browOuterUp'+side, np.clip(2*(g[:,3+i]-rest[3+i]),0,1), .16)
            adjust('mouthSmile'+side, np.clip(3*(g[:,6]-rest[6]),0,1), .2)
        adjust('mouthPucker', np.clip(2*(rest[5]-g[:,5]),0,1), .15)
    if smooth:
        # Keep the sender's fast speech filters. Damp uncertain observations
        # and ease out of a short hold without interpolating across cuts.
        last = None
        for i in range(len(b)):
            if cuts[i]:
                last = None
            if not face[i]:
                continue
            if last is not None and i-last <= max(2,round(.25*fps)):
                alpha = .45 if i-last > 1 else .5+.5*quality[i]
                if alpha < 1:
                    for values in (b,p,jaw):
                        values[i] = alpha*values[i]+(1-alpha)*values[last]
            last = i
    return b,p,jaw
