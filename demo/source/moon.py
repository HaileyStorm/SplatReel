"""An original, looping camera-space jellyfish study built entirely from splats."""
import numpy as np
from numpy import sin, cos, pi

TAU = 2 * pi
WIDTH, HEIGHT, FOCAL = 1280, 640, 1792
LENS = FOCAL, FOCAL, WIDTH // 2, HEIGHT // 2
FRAMES, RATE = 96, 24
STRIDE = 32
SPLAT = np.dtype([("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("wxyz", "u1", 4)])


def rgb(a, b, t):
    return tuple(x + (y-x)*t for x, y in zip(a, b))


def frame(index):
    rng = np.random.default_rng(921)
    random = rng.random
    time = TAU * (index % FRAMES) / FRAMES
    parts = []

    def add(x, y, z, size, color, opacity, thin=1., angle=0.):
        x, y, z, size, r, g, b, opacity, thin, angle = [
            a.ravel() for a in np.broadcast_arrays(x, y, z, size, *color, opacity, thin, angle)]
        a = np.zeros(x.size, dtype=SPLAT)
        # Dyadic centers, quarter-pixel spacing at the center of the tank.
        world = np.column_stack((x-WIDTH/2, y-HEIGHT/2, FOCAL+z))
        a['xyz'] = np.rint(world * 4) / 2048
        widths = np.column_stack((size, size*thin, size*.8))
        a['scale'] = np.maximum(1, np.rint(widths * 8)) / 4096
        a['rgba'] = np.clip(np.rint(np.column_stack((r, g, b, opacity*255))), 0, 255)
        a['wxyz'][:, [1, 2]] = 128
        a['wxyz'][:, 0] = np.rint(128 + 127*cos(angle/2))
        a['wxyz'][:, 3] = np.rint(128 + 127*sin(angle/2))
        parts.append(a)

    # Submerged light, slightly defocused motes and flecks near the surface.
    add([150, 520, 1020], [70, -65, 345], 270, [330, 275, 360],
        (0, 69, 148), [.45, .54, .40], .64)
    v = np.arange(14)
    add(80 + 86*v, -18 + 22*sin(v*7+time), 200, 260,
        (0, 112, 206), .091+.05*cos(v*11), .08+.03*sin(3*v), 1.94+.09*cos(v*5))
    n = 480
    x, y = random(n)*1650-130, random(n)**2*95-78
    add(x+8*sin(2*time+x/65), y+3*cos(x/42+time), 180, 5+random(n)*23,
        (0, 145, 247), random(n)*.53, .13+random(n)*.45, .24*sin(x/50))
    # High-frequency glints ride the smaller surface waves.
    n = 635
    x = random(n)*1480-65
    y = 58*random(n)+11*sin(x/60+time)+17*cos(x/135-2*time)-34
    add(x,y,151,.5+random(n)*3.,(75,199,255),random(n)**2*.84,.38,.15*cos(x/17))
    n = 1610
    x, y, z = random(n)*1630-190, random(n)*880-120, 740*random(n)-320
    scatter = random(n)
    add(x+9*sin(time+y/80), y+20*cos(time+z/60), z,
        .62+5.3*scatter**5, rgb((0, 75, 177), (91, 213, 255), random(n)),
        .12+.85*(1-scatter)**2*(.72+.28*sin(2*time+z)))

    # The bell contracts quickly and relaxes between strokes. Each strand
    # below follows the wave with a delay proportional to its arc length.
    beat = 3*time
    pulse = lambda phase: (.5+.5*cos(phase))**2
    a = .83+.12*sin(time+.4)+.07*sin(beat-.7)
    tx, ty = cos(a), sin(a)
    x0 = 387+37*cos(time)+12*sin(beat)
    y0 = 277+32*sin(time)+14*sin(beat-.2)
    z0 = 24*cos(time)
    cant = .36+.075*sin(time)
    c, s = cos(cant), sin(cant)
    radius = 215-34*pulse(beat-.48)
    rise = 146+37*pulse(beat)
    warm, ice = (255, 59, 10), (7, 144, 255)

    def rotate(axial, radial, depth):
        u = axial*c-depth*s
        return x0+tx*u-ty*radial, y0+ty*u+tx*radial, z0+depth*c+axial*s

    def dome(v, theta):
        r = radius*sin(v)*(1+.064*sin(v)**3+.018*cos(16*theta)*sin(v)**2)
        u = -rise*cos(v) + sin(v)**6*(8*cos(16*theta)+3*sin(4*theta+time))
        return rotate(u, r*cos(theta), r*sin(theta))

    # More samples along the rim, where the membrane changes direction.
    for n, fine in [(1664, False), (4310, True)]:
        theta = TAU*random(n)
        v = np.arccos(1-1.09*random(n))
        glow = np.clip((v-.45)*.97 + .18*cos(theta-1.2), 0, 1)
        color = rgb(warm, ice, glow**1.6)
        if fine:
            size = .56+1.13*random(n)**3
            strength = .33+random(n)**3*.95
            color = rgb(color, (238,246,255), random(n)**6)
        else:
            size = 6+9*random(n)
            strength = (.021+.057*(.5+.5*cos(16*theta)))*(.9+.2*cos(beat-2*v))
        add(*dome(v,theta), size, color, strength)
    for ring in range(2):
        theta = TAU*np.arange(640)/640
        add(*dome(1.65-.09*ring+.01*sin(32*theta),theta), .68+random(len(theta))**2*1.22,
            rgb((255, 157, 115),(15, 206, 255),.5+.43*cos(theta-.85)), .33+random(len(theta))*.64)
    v = np.linspace(.065, 1.65, 85)
    for k in range(16):
        theta = k*TAU/16+.035*sin(5*v+time)
        pos = dome(v, theta)
        add(*pos, .85+1.1*random(v.size), rgb((255, 139, 44), (48, 197, 255), (v/1.65)**2),
            .22+random(v.size)*.36)
    for k in range(4):
        v = np.linspace(0, TAU, 112)
        theta = k*TAU/4 + .46*sin(v)
        pos = dome(.55+.21*cos(v), theta)
        add(*pos, 3+.6*cos(6*v), (255, 100, 28), .21+.07*sin(beat))
    add(*rotate(-94,0,0),84,(254, 33, 3),.86)
    add(*rotate(-101,0,0),52,(255, 136, 29),.61)

    def stream(t, theta, span, width, curl):
        # A long, gently rising wake. Independent lateral and depth modes
        # vary with distance from the bell, with no camera-space image warp.
        q = beat-5.2*t
        r = (215-34*pulse(q-.48)) * span
        blend = 1-np.exp(-5*t)
        stretch = 1-.38*blend+.23*sin(4*t+time+theta)*blend
        off = r*stretch*np.cos(theta+curl)
        dist = r*stretch*np.sin(theta+curl)
        x, y, z = rotate(6+8*cos(16*theta), off, dist)
        wave = (31+width)*sin(7*t-2*time+theta*.78) + 29*cos(12*t-time+theta)
        u = 865*t + 21*(sin(q)-sin(beat))
        v = 268*t - 202*t*t + wave*blend
        return (x+u*(.54+.46*blend),
                y+v+65*t*sin(time+theta)+65*t*cos(3*t+theta),
                z+84*blend*sin(5*t-time+theta))

    # Contractile frilled oral arms, made of curled translucent ribbons.
    for k in range(4):
        theta = k*TAU/4+.44
        n = 795
        t = np.sort(random(n))*(.79+.054*k)
        phase = 6*t-time+k*1.72
        w = (.18+.82*sin(np.minimum(1,t*1.19)*pi))*(32+15*sin(13*t+theta))
        side = 2*random(n)-1
        x,y,z = stream(t,theta,.24,6.,.66*sin(phase))
        edge = w*side
        frill = np.abs(side)**2.5 * (13*cos(136*t+theta+phase)+7*cos(193*t-3*time))
        y += edge*cos(phase*1.2)+frill
        z += edge*sin(phase*1.2)+frill
        x += 9*sin(17*t+2*theta-time)*side
        color = rgb((255,92,39),(69,175,255), np.clip(t*1.4,0,1))
        add(x,y,z,1.1+1.9*random(n),color,(.22+.52*np.abs(side)**3)*(1-.57*t))
        add(x[::7],y[::7],z[::7],10+4*random(t[::7].size),
            rgb((255,91,36),(38,102,249), t[::7]),.06)
        add(x[::2]+sin(31*t[::2]),y[::2]+3,z[::2],.72+random(t[::2].size)**2,
            rgb((255,186,120),(164,225,255),t[::2]),.52+random(t[::2].size)*.44)
    # Fine trailing tentacles. Orient each elliptical footprint along the
    # projected local tangent to keep the strands continuous while turning.
    for k in range(23):
        theta = TAU*(k+.5)/23
        t = np.linspace(0, .56+.57*random(), 158)
        x,y,z = stream(t,theta,1.06,29.,t*.29*sin(k))
        u, v = np.gradient(x), np.gradient(y)
        bright = random(t.size)**5
        color = rgb((255,131,73), (27,160,251), .5+.49*sin(k*7.71+3*t))
        size = np.maximum(1.4,.68*np.hypot(u,v))
        add(x,y,z,size,color,(.21+.59*bright)*(1-.49*t),(.55+.45*bright)/size,
            np.arctan2(v,u))
        grains = slice(None,None,3)
        count = len(t[grains])
        add(x[grains]+random(count)*4-2,y[grains]+random(count)*6-3,z[grains],
            .66+1.3*random(count)**3, rgb((255,160,90),(81,222,255),.5+.48*sin(k*7.71)),
            .27+.62*random(count))
    return np.concatenate(parts).tobytes()
