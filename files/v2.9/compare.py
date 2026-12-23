import cv2, numpy as np
from pathlib import Path
test = Path('/home/pasindu/real_data/testclips')
for clip, short in [('my_video','myvideo'), ('matric_comparison','matric')]:
    data = test / 'built/holdout' / clip
    indices = np.load(data / 'params.npz')['source_frame']
    captures = [cv2.VideoCapture(str(test / 'renders' / (clip+'.mp4'))),
                cv2.VideoCapture('/tmp/'+clip+'-v28-step1000.mp4')]
    writer = cv2.VideoWriter('/tmp/'+short+'-v29-comparison.mp4', cv2.VideoWriter_fourcc(*'mp4v'),
                             captures[0].get(cv2.CAP_PROP_FPS), (1536,512))
    assert writer.isOpened()
    pos = -1
    for i, source in enumerate(indices):
        while pos < source:
            frames = [c.read() for c in captures]
            assert all(ok for ok, _ in frames)
            pos += 1
        real = cv2.imread(str(data / f'{i:04d}.jpg'))
        mask = cv2.imread(str(data / f'{i:04d}_mask.png'),0)[...,None] / 255
        panel = np.hstack([np.uint8(frame*mask) for frame in [real]+[f for _,f in frames]])
        for j, name in enumerate(('Real','v2.5','v2.8 step 1000')):
            cv2.putText(panel,name,(10+j*512,32),cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),2)
        writer.write(panel)
    writer.release()
    for cap in captures:
        cap.release()
    print(short, len(indices))
