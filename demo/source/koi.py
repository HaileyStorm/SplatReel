"""Registered splats of a pond. Each fish bends along its own swimming path."""
import numpy as np
from numpy import pi, sin, cos

WIDTH, HEIGHT = 1280, 640
FRAMES, RATE, STRIDE = 144, 24, 16
TAU = pi*2
LENS = (0, 0, 0, 0)
POINT = np.dtype([('xyz', '<u2', 3), ('slope', 'u1', 2), ('shape', 'u1', 4), ('color', 'u1', 4)])


def mix(a, b, t):
    return tuple(c*(1-t)+d*t for c,d in zip(a,b))


def frame(index):
    time = TAU*(index % FRAMES)/FRAMES
    rng = np.random.default_rng(153)
    rand = rng.random
    layers = []

    def paint(x, y, z, a, b, theta, rgb, opacity=1):
        x, y, z, a, b, theta, r, g, blue, opacity = [
            q.ravel() for q in np.broadcast_arrays(x,y,z,a,b,theta,*rgb,opacity)]
        p = np.zeros(x.size,dtype=POINT)
        p['xyz'] = np.clip(np.rint(np.column_stack((x*16, y*16, z))), 0, 65535)
        p['slope'] = 128
        p['shape'][:,0] = np.clip(np.rint(10*a), 1,255)
        p['shape'][:,1] = np.clip(np.rint(10*b), 1,255)
        p['shape'][:,2] = np.rint(128*theta/pi+128).astype('i4') & 255
        p['shape'][:,3] = 5
        p['color'] = np.clip(np.rint(np.column_stack((r,g,blue,opacity*255))), 0,255)
        layers.append(p)

    # A field of watery glazes at a single depth.
    y,x = np.mgrid[0:665:29, 0:1308:32]
    x=x+9*sin(y*3)
    light = (.5+.25*sin(x/105+y/62)+.25*cos(x/183-y/140))
    paint(x,y,65535,25,24,0,mix((1,14,30),(15,78,89), light))
    n=850
    x,y=WIDTH*rand(n),HEIGHT*rand(n)
    paint(x,y,65535,6+17*rand(n),3+6*rand(n),.42*sin(x/210-y/48),
          mix((4,16,35),(76,163,138),rand(n)**3),.22*rand(n))
    # Submerged pebbles and caustics.
    n=580
    x,y=WIDTH*rand(n),HEIGHT*rand(n)
    paint(x,y,65535,2+6*rand(n),1+4*rand(n),.6*sin(x/20),
          mix((2,16,31),(195,153,69),rand(n)**3),.5*rand(n))

    background=list(layers)
    layers=[]

    # Arc length keeps the travel speed even on the tighter ends of the pond.
    q=np.linspace(0,TAU,2049)
    path=np.column_stack((413*cos(q),192*sin(q)+24*sin(2*q)))
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]

    def fish(distance, scale, z, style):
        phase = 7*time + 1.9*style

        def spine(s):
            t=np.interp((distance-s*scale)%arc[-1],arc,q)
            dx,dy=-413*sin(t),192*cos(t)+48*cos(2*t)
            tangent=np.arctan2(dy,dx)
            # Amplitude grows behind the head and peaks at the tail.
            wave=(4+36*(s/370)**2.4)*sin(s/63-phase) + 7*sin(3*t+time)
            return 640+413*cos(t)-wave*sin(tangent), 315+192*sin(t)+24*sin(2*t)+wave*cos(tangent)

        def body(s, v, h, w, ang, color, opacity=1, depth=0):
            s=np.asarray(s)
            x,y=spine(s)
            x2,y2=spine(s+.25)
            a=np.arctan2(y-y2,x-x2)
            paint(x-v*scale*sin(a), y+v*scale*cos(a), z+depth, scale*h, scale*w, a+ang, color, opacity)

        def radius(s):
            return np.interp(s, [0,7,18,46,88,126,175,224,252,274],
                             [7,16,24,34,40,38,28,16,11,7])

        white=(250,238,201)
        red=(245,66,10) if style==0 else (248,135,10)
        black=(15,22,34)
        fin=white if style!=2 else (243,173,50)
        # Underwater shadow offset from the body.
        s=np.arange(4,304,12)
        body(s,16,17,radius(s)*.65,0,(2,14,25),.48,900)
        # Ray fins with translucent webbing and a forked caudal fin.
        for sign in [-1,1]:
            for root,length,span in [(70,64,46),(155,43,24),(253,99,42)]:
                v,u=np.mgrid[0:1:10j,0:1:16j]
                if root==253:
                    r=length*u*(.75+.33*v)
                    d=span*u*(.83*v+.2)+4
                    wag=9*u*sin(phase-.9)
                else:
                    r=length*u*(.88-.38*v+.28*sin(pi*v))+12*v
                    d=radius(root)*.66+span*u*(.44+.42*v+.22*sin(pi*v))
                    wag=6*u*sin(3*time+.95*style+root)
                body(root+r,sign*(d+wag),4.8,1.85,sign*(-.42-.14*v),
                     mix(fin,red,.48*(1-u)),(.36+.16*cos(v*9*pi))*(1-.6*u),400)
                body(root+r[-1],sign*(d[-1]+wag[-1]),3.4,.75,sign*(-.41),fin,.59,300)

        # Sample a rounded back, with stable scale and patch locations in
        # body coordinates. Changes in light follow the motion of the spine.
        v,s=np.mgrid[-.96:.96:17j,0:274:66j]
        side=radius(s)*v
        spots=(sin(s/26+style)+.46*cos(4*v+s/19)+.26*sin(s/8-2*v)+.2*cos(8*v))
        ink=sin(s/15-2*v+style)*cos(s/52+v*2)
        if style==0:
            orange=(spots>.04) | ((s<42) & (abs(v)<.72))
            dark=(ink>.51)&(s>53)
        elif style==1:
            orange=(spots<.16) | ((s<55) & (abs(v)>.23))
            dark=(ink<-.75)
        else:
            orange=spots>-.31
            dark=(ink>.26)
        pigment=tuple(np.where(dark,b,np.where(orange,r,w)) for b,r,w in zip(black,red,white))
        lamp=(.58+.45*np.sqrt(1-v*v)-.15*v+.086*cos(2*time+s/31+7*v))
        color=tuple(x*lamp for x in pigment)
        body(s,side,4.3,1.7+.063*radius(s),0,color,.98,-280*np.sqrt(1-v*v))
        # Shimmer along the flanks and dorsal fin.
        s+=np.arange(17)[:,None]%2*2.1
        body(s,side,1.8,.9,pi*.5,white,(.05+.26*rand(s.shape))*(1-.57*v),-390)
        s=np.arange(83,222,3)
        body(s,2*sin(s/22),4.1,2+1.4*sin(s/54),.14,fin,.45,-480)
        body(s,-2,2,.54,.02,white,.66,-530)
        for side in [-1,1]:
            # Gill cover, eye surround, pupils and reflected pinpoint.
            u=np.linspace(0,1,16)
            body(49-8*u**2,side*(9+20*u),2.5,.92,side*.89,black,.38,-370)
            for r,color in [(6,black),(4.6,(240,181,84)),(3.4,(2,11,25))]:
                body(31,side*24,r,.93*r,0,color,1,-490)
                body(31,side*24,r*.76,.71*r,0,color,1,-495)
            body(30,side*24-1.6,1.22,1.,0,(255,255,252),1,-510)
            body(4+u*13,side*(11+13*u**.7),1.35,.53,-side*.8,fin,.54,-420)
        body(1,0,8,1.55,pi/2,red,.78,-400)

    for k,(phase,scale) in enumerate([(.12,.99),(.462,.86),(.795,1.06)]):
        fish(arc[-1]*(phase+time/TAU),scale,40000-3000*k,k)

    fish_layers=layers
    layers=background

    # Water lilies around the banks. Each pad has a notch, a radial
    # gradient, pale veins and glints from the small surface waves.
    for x,y,r,t in [(55,75,74,1.2),(131,139,62,2.5),(46,204,59,4.2),(168,32,49,.6),
                    (1179,569,87,1.3),(1252,431,66,.5),(1078,601,42,2.1),
                    (1198,51,47,1.7),(141,561,47,2.7),(73,603,72,.6)]:
        a,q=np.mgrid[.24:TAU-.20:53j,.07:1:11j]
        r1=q*r*(1+.051*cos(3*a+y)+.023*sin(7*a)+.025*cos(5*a+t))
        dx,dy=r1*cos(a+t),r1*sin(a+t)*.79
        paint(x+dx+5,y+dy+9,59000,5.7,4.8,0,(1,13,25),.55)
        value=.30+.26*q-.24*cos(a+t)+.19*cos(2*a+2*t)+.11*cos(q*42+17*a+t)
        paint(x+dx,y+dy,58000,4.6,4.,a+t,
              mix((2,39,47),(122,178,86),value),.97)
        paint(x+dx[::6],y+dy[::6],57500,3.1,.62,a[::6]+t,(125,188,99),.36)
        paint(x+dx[:,-1],y+dy[:,-1],57000,3.8,.81,a[:,-1]+t+pi/2,(152,189,92),.61)
    for x,y,r in [(106,89,46),(1207,517,52),(88,582,30)]:
        for j in range(3):
            a,u=np.mgrid[0:TAU-.04:10j,.04:1:10j]
            a+=j*.29+x
            rad=u*r*(1-j*.22)
            c=mix((222,33,95),(255,241,231),u*(.86-.13*cos(3*a)))
            paint(x+rad*cos(a),y+.82*rad*sin(a),54500-j*300,3.5,1.36+4.8*sin(u*pi),a,c,.87)
        a=np.arange(23)*2.4
        paint(x+np.sqrt(a)*1.2*cos(a),y+np.sqrt(a)*sin(a),53000,1.9,1.6,0,
              mix((252,147,18),(255,245,113),rand(a.size)),.94)

    layers.extend(fish_layers)
    # Fine wavelets and refracted patches sweep across fish and foliage.
    a = np.linspace(.0, TAU, 84)
    for x,y,r in [(261,194,70),(871,522,47),(710,291,38),(1098,110,53)]:
        wave=(time/TAU+x*.7)%1
        q=(.3+wave)*r
        shine=(.52+.35*sin(4*a+.85))*sin(wave*pi)**2
        paint(x+q*cos(a), y+.61*q*sin(a), 14200, q/14, .77, a+pi/2, (130,213,217), shine*.56)
    n=700
    x,y=rand(n)*1280,rand(n)*640
    gleam=sin(x/100+y/33+time)**6
    paint(x+5*sin(y+time),y+5*cos(x+time),8000,.75+5*rand(n)**3,.55+rand(n),
          .23*cos(y/69),mix((60,147,164),(243,242,210),gleam),.12+.72*rand(n)**4)
    return np.concatenate(layers).tobytes()
