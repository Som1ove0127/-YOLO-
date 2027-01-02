"""Original web kitchen. Build with Blender via build_demo_kitchen.py --web."""
from math import cos, sin, pi, tau
from random import Random

from kitchen_geometry import Shapes
from kitchen_cook import tailor


def range_top(g):
    # Two concentric rings of burner ports. Ceramic surface at .918 m.
    g.box('steel',(.085,.245,.905),(.83,.485,.010),.024)
    g.box('glass',(.085,.245,.913),(.825,.48,.010),.021)
    for x in (-.11,.28):
        y = .248
        g.lathe('steel',(x,y,.918),[(.106,0),(.108,.002),(.107,.005),(.099,.006),(.087,.003),(.065,.003)],48)
        g.lathe('iron',(x,y,.921),[(.068,0),(.069,.003),(.065,.010),(.059,.011),(.059,.018)],48)
        g.lathe('brass',(x,y,.935),[(.059,0),(.064,.002),(.064,.008),(.060,.010)],48,.8)
        for i in range(36):
            a = tau*i/36
            g.box('iron',(x+.064*cos(a),y+.064*sin(a),.941),(.003,.004,.006),0,rot=(0,0,a))
        g.lathe('iron',(x,y,.944),[(.067,0),(.067,.004),(.065,.006),(.037,.006),
                                  (.033,.004),(.026,.004),(.026,.008),(.024,.009)],48)
        g.lathe('iron',(x,y,.92),[(.145,0),(.149,.002),(.15,.009),(.148,.012),
                                  (.14,.012),(.138,.01),(.138,0)],64)
        for j in range(4):
            a = pi/4+j*pi/2
            def bar(r,z,size,tilt):
                g.box('iron',(x+r*cos(a),y+r*sin(a),z),size,.003,rot=(0,tilt,a))
            bar(.137,.95,(.035,.016,.053),.34)
            bar(.107,.977,(.077,.015,.016),0)
            bar(.08,.982,(.03,.015,.006),0)
        g.lathe('china',(x+.018,y+.075,.921),[(.005,0),(.005,.027),(.003,.03)],12)
        g.lathe('steel',(x+.018,y+.075,.951),[(.002,0),(.002,.008)],10)
    for i,x in enumerate((.047,.123)):
        # The left dial is a separate local pivot. Tick marks stay on the hob.
        g.part = 'dial' if i==0 else 'room'
        dx,dy = (0,0) if i==0 else (x,.066)
        g.lathe('steel',(dx,dy,.918),[(.023,0),(.023,.003),(.017,.005),(.019,.022),(.018,.024)])
        g.lathe('iron',(dx,dy,.942),[(.017,0),(.017,.002)])
        g.box('brass',(dx,dy+.011,.945),(.003,.011,.001),0)
        g.part = 'room'
        for j in range(9):
            a = (j-3)*.52
            g.box('china',(x+.028*cos(a),.066+.028*sin(a),.9185),(.003,.001,.0003),0,rot=(0,0,a))

    # Enameled casserole with a curved heel, steel bead, concentric lid and brass finial.
    g.part = 'pot'
    origin = (0,0,0)
    g.lathe('iron',origin,[(.105,0),(.112,.001),(.115,.004)],64)
    g.lathe('enamel',origin,[(.114,.002),(.119,.006),(.125,.014),(.13,.028),(.133,.088),
                             (.136,.105),(.136,.116),(.134,.118),(.131,.117),(.128,.012)],80)
    g.lathe('steel',origin,[(.133,.111),(.137,.112),(.137,.115),(.134,.116)],80)
    g.lathe('gasket',origin,[(.135,.116),(.135,.12)],80)
    lid = [(.138,.119),(.14,.12),(.14,.124),(.137,.127),(.126,.13),(.122,.134)]
    for r,z in ((.112,.137),(.089,.142),(.066,.147)):
        lid += [(r+.002,z),(r,z+.002),(r-.003,z+.002),(r-.005,z)]
    g.lathe('enamel',origin,lid+[(.034,.151),(.021,.151)],80)
    g.lathe('iron',origin,[(.018,.15),(.018,.154)])
    g.lathe('brass',origin,[(.014,.153),(.012,.159),(.015,.165),(.026,.17),(.027,.176),
                            (.026,.181),(.021,.183),(.011,.183)],48)
    for s in (-1,1):
        points = [(s*x,y,z) for x,y,z in [(.124,-.05,.088),(.166,-.051,.098),
                  (.18,-.046,.104),(.185,-.033,.105),(.185,.033,.105),
                  (.18,.046,.104),(.166,.051,.098),(.124,.05,.088)]]
        g.tube('enamel',points,[.013,.009,.009,.009,.009,.009,.009,.013],n=12)
        for y in (-.05,.05):
            g.ball('enamel',(s*.124,y,.088),(.017,.016,.019))
    g.part = 'room'


# Interior wall planes. Blender +Y points toward the backsplash.
HALF_WIDTH = 2.01
BACK = .715
FRONT = -4.6
HEIGHT = 3.


def shell(g):
    depth = BACK-FRONT
    mid = (BACK+FRONT)/2
    g.box('limewash',(0,BACK+.06,HEIGHT/2),(2*HALF_WIDTH,.12,HEIGHT),0)
    for side in (-1,1):
        # Both returns reach past the camera. A skirting board covers the
        # perimeter seam without extending the floor through the window wall.
        g.box('limewash',(side*(HALF_WIDTH+.06),mid,HEIGHT/2),(.12,depth,HEIGHT),0)
        g.box('china',(side*(HALF_WIDTH-.009),mid,.05),(.018,depth,.10),.002)
    g.box('china',(0,BACK-.009,.05),(2*HALF_WIDTH,.018,.10),.002)
    count = 13
    width = 2*HALF_WIDTH/count
    # Continuous subfloor under the narrow joints between individual boards.
    g.box('walnut',(0,mid,-.025),(2*HALF_WIDTH,depth,.022),0,.38)
    for i in range(count):
        x = -HALF_WIDTH+(i+.5)*width
        g.box('ash',(x,mid,-.008),(width-.001,depth,.016),.001,.55+.22*sin(28*i)**2)


def cabinets(g):
    g.box('grout',(0,.745,1.27),(2*HALF_WIDTH,.06,.84),0)
    g.box('pine',(0,.345,.356),(3.48,.67,.7),.003)
    g.box('pine',(.416,.345,.782),(2.642,.67,.17),0)
    g.box('pine',(-1.627,.345,.782),(.228,.67,.17),0)
    g.box('iron',(0,.343,.05),(3.42,.59,.1),0)
    # Leave a rectangular opening for the inset basin.
    for x,y,w,d in ((.4225,.33,2.685,.77),(-1.6425,.33,.245,.77),
                    (-1.22,.0195,.60,.149),(-1.22,.6045,.60,.221)):
        g.box('stone',(x,y,.885),(w,d,.03),.001)
    g.box('stone',(0,-.054,.885),(3.53,.01,.03),.003)
    g.box('stone',(0,.692,.931),(3.53,.03,.062),.003)
    for i in range(5):
        for j in range(17):
            x = (j-8)*.262+(.131 if i%2 else 0)
            left, right = max(-HALF_WIDTH,x-.1295), min(HALF_WIDTH,x+.1295)
            if right-left > .006:
                g.box('tile',((left+right)/2,.705,.977+i*.155),(right-left,.019,.152),.003,
                      .86+.14*(cos(2*i+j*7)**2))
    def door(x,z,w,h,depth,mat,vertical=False):
        g.box(mat,(x,depth+.017,z),(w,.033,h),.003,.83)
        for s in (-1,1):
            g.box(mat,(x+s*(w/2-.021),depth-.004,z),(.042,.014,h),.002)
            g.box(mat,(x,depth-.004,z+s*(h/2-.021)),(w-.084,.014,.042),.002)
        if vertical:
            a,b = (x+w/2-.061,depth-.039,z-.24),(x+w/2-.061,depth-.039,z-.12)
        else:
            a,b = (x-.076,depth-.039,z+h/2-.067),(x+.076,depth-.039,z+h/2-.067)
        g.tube('brass',[(a[0],depth+.002,a[2]),a,b,(b[0],depth+.002,b[2])],.005,n=10)
    for x in (-1.503,-1.033,-.563,.733,1.145,1.55):
        if x==.733:
            for j in range(3):
                door(x,.228+.255*j,.411,.25,-.018,'sage')
        else:
            door(x,.485,.465 if x<0 else .397,.76,-.018,'sage')
    for x in (-1.37,-.73,.9,1.5):
        g.box('sage',(x,.63,1.94),(.61,.35,.72),.006)
        door(x,1.94,.595,.712,.427,'sage',True)
        g.box('light',(x,.515,1.575),(.555,.018,.006),.002)
    g.box('steel',(.085,.5,1.69),(.95,.48,.066),.009)
    g.box('glass',(.085,.256,1.694),(.94,.013,.05),.003)
    g.box('steel',(.085,.64,1.98),(.38,.38,.54),.008)
    g.box('iron',(.085,.5,1.653),(.76,.32,.01),.005)
    for i in range(24):
        g.box('steel',(-.27+i*.031,.5,1.647),(.009,.30,.004),0,.64)
    for s in (-1,1):
        g.lathe('light',(.085+s*.40,.342,1.653),[(.03,0),(.03,.005)],20)
    for j in range(5):
        g.ball('light',(.332+j*.031,.249,1.693),(.004,.002,.004),n=8)
    # Flush oven, rails, vent slots, dial markings and a recessed glass door.
    g.box('steel',(.085,-.01,.49),(.808,.058,.752),.009)
    g.box('glass',(.085,-.043,.426),(.79,.016,.589),.009)
    g.box('iron',(.085,-.052,.404),(.652,.007,.366),.003)
    for i in range(5):
        g.box('glass',(.085,-.056,.30+i*.052),(.61,.001,.006),0)
    for j in range(25):
        g.box('iron',(-.24+j*.027,-.04,.741),(.016,.006,.009),.002)
    g.tube('steel',[(-.234,-.046,.667),(-.234,-.099,.667),(.404,-.099,.667),(.404,-.046,.667)],.013,n=12)
    g.box('glass',(.085,-.041,.803),(.207,.017,.073),.005)
    for i,segments in enumerate(('bc','abged','abcdef','abcdfg')):
        x = .085+(.023 if i>=2 else -.023)+(i%2-.5)*.018
        for label in segments:
            if label in 'agd':
                g.box('light',(x,-.05,.816-.013*'agd'.index(label)),(.01,.002,.0014),0)
            else:
                g.box('light',(x+(.006 if label in 'bc' else -.006),-.05,
                               .803+(.0065 if label in 'bf' else -.0065)),(.0014,.002,.01),0)
    for z in (.798,.808):
        g.box('light',(.085,-.05,z),(.002,.002,.002),0)
    for x in (-.181,.351):
        g.lathe('iron',(x,-.039,.802),[(.033,0),(.033,.005),(.026,.008)],rot=(pi/2,0,0))
        g.lathe('steel',(x,-.046,.802),[(.026,0),(.026,.022),(.024,.024)],rot=(pi/2,0,0))
        g.box('iron',(x,-.071,.82),(.002,.002,.011),0)
        for i in range(11):
            a = (i-5)*.46
            g.box('iron',(x+.041*sin(a),-.039,.802+.041*cos(a)),(.002,.002,.004),0,rot=(0,a,0))
    # Side window, sill and casing at the end of the counter.
    g.box('daylight',(-2.004,.16,1.63),(.018,.94,1.34),0)
    for j in (-1,0,1):
        g.box('china',(-1.98,.16+.47*j,1.63),(.046,.033,1.4))
        g.box('china',(-1.979,.16,1.63+.68*j),(.046,.988,.036))
    g.box('ash',(-1.924,.16,.931),(.194,1.07,.048),.008)
    # Short horizontal blinds at the top of the window.
    for j in range(8):
        g.box('ash',(-1.939,.16,2.288-.041*j),(.069,1.012,.006),.002,rot=(0,.38,0))
    for y in (-.21,.53):
        g.tube('linen',[(-1.898,y,2.31),(-1.898,y,1.979)],.003)


def furnishings(g):
    rng = Random(807)
    # A rail of utensils leaves the middle of the backsplash free for the pot labels.
    g.tube('brass',[(.434,.695,1.414),(.434,.626,1.414),(1.335,.626,1.414),(1.335,.695,1.414)],.008,n=12)
    for i,x in enumerate((.53,.627,.727,.844)):
        g.tube('brass',[(x,.612,1.363),(x,.635,1.398),(x,.636,1.426),(x,.61,1.429),
                        (x,.599,1.414),(x,.599,1.377),(x,.58,1.381)],.003)
        g.tube('walnut' if i<2 else 'steel',[(x,.591,1.378),(x,.591,1.24-i*.011)],.008)
        if i==0:
            g.ball('walnut',(x,.59,1.216),(.029,.009,.043),rot=(0,0,-.31))
        elif i==1:
            g.box('walnut',(x,.59,1.193),(.064,.011,.084),.004,rot=(-.1,.08,.16))
        elif i==2:
            g.ball('steel',(x,.58,1.194),(.042,.023,.042))
        else:
            for j in range(6):
                a = j*pi/6
                g.tube('steel',[(x+r*cos(a),.59+r*sin(a),z) for r,z in
                      [(0,1.224),(.031,1.155),(.024,1.119),(0,1.11),(-.024,1.119),
                       (-.031,1.155),(0,1.224)]],.0014,n=5)
    for i,(x,y,r,h) in enumerate(((-.41,.55,.058,.16),(-.545,.557,.063,.205),(-.691,.558,.068,.135))):
        g.lathe('china',(x,y,.9),[(r*.9,0),(r,.008),(r,h-.014),(r*.97,h-.009),(r*.88,h)],28)
        g.lathe('ash',(x,y,.9+h),[(r,-.004),(r,.008),(r*.95,.01)])
        for k in range(i+1):
            g.lathe('pine',(x,y,.90+h-.037-.006*k),[(r+.0006,0),(r+.0006,.002)],28)
    for x,y,z,r in ((.98,.542,.28,.041),(1.106,.551,.213,.051)):
        g.lathe('olive',(x,y,.90),[(r*.9,0),(r,.01),(r,z*.65),(.014,z*.75),(.013,z)])
        g.lathe('linen',(x,y,.9),[(r+.001,.038),(r+.001,z*.55)])
        g.lathe('brass',(x,y,.90+z),[(.015,-.031),(.015,.003),(.013,.007)])
        g.ball('olive',(x,y-r-.001,.999),(.016,.002,.023),rot=(0,.36,0))
    g.box('ash',(.803,.21,.913),(.474,.337,.026),.032,bevel=.004)
    for j in range(3):
        g.box('walnut',(.59,.104+j*.02,.9261),(.016,.003,.0005),0)
    for i,(x,y,r) in enumerate(((.688,.201,.046),(.787,.242,.05),(.735,.293,.042),(.862,.316,.035))):
        g.ball('tomato',(x,y,.926+r*.91),(r,r,r*.925),.72+.08*i,n=20)
        z = .926+r*1.83
        for j in range(5):
            a = tau*j/5+3*i
            g.tube('herb',[(x,y,z),(x+.009*cos(a),y+.009*sin(a),z+.004),
                           (x+.021*cos(a),y+.021*sin(a),z-.003)],[.003,.004,.0004],n=5)
        g.tube('pine',[(x,y,z),(x-.004,y+.003,z+.011)],.002)
    # Chef's knife laid flat, edge pointing away from the operator.
    g.mesh('steel',[(.693,.117,.927),(.762,.086,.927),(.898,.086,.927),
                    (.898,.123,.927),(.752,.123,.927)],[(0,1,2,3,4)])
    g.box('iron',(.955,.103,.936),(.128,.029,.02),.009)
    for x in (.918,.987):
        g.lathe('steel',(x,.103,.946),[(.003,0),(.003,.001)],10)
    # A folded striped linen towel hangs over the edge of the worktop.
    offsets = [0,.016,.02,.024,.029,.032,.175,.178,.183,.187,.191,.207]
    for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
        rows = []
        for y,z in [(-.077,.602),(-.079,.635),(-.078,.79),(-.07,.884),(-.064,.9),(-.052,.906),(.148,.906)]:
            rows.append([(1.165+u,y+.008*cos(128*u)*(z<.87),z+.004*sin(118*u)) for u in (a,b)])
        g.skin('weave' if i in (1,3,7,9) else 'linen',rows,closed=False)
    # A real rolled rim, arched neck, aerator, tap lever and sink strainer.
    profile = [(.343,.23,.902),(.335,.224,.907),(.285,.188,.907),
               (.268,.17,.896),(.258,.16,.77),(.236,.14,.749),(.215,.129,.747)]
    basin = []
    for w,d,z in profile:
        r = .028
        basin.append([(-1.22+sx*(w-r)+r*cos((i+j/6)*pi/2),.294+sy*(d-r)+r*sin((i+j/6)*pi/2),z)
                      for i,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))) for j in range(7)])
    g.skin('steel',basin)
    g.box('steel',(-1.22,.294,.745),(.48,.276,.004),.02,.64)
    for r,c in ((.048,'steel'),(.033,'iron'),(.018,'steel')):
        g.lathe(c,(-1.22,.31,.747),[(r,0),(r,.004-r*.065)])
    g.tube('steel',[(-1.22,.58,.91)]+[(-1.22,.485+.095*cos(j*pi/22),1.161+.095*sin(j*pi/22))
                  for j in range(23)]+[(-1.22,.39,1.124)],.014,n=12)
    for y,z,h,r in ((.58,.9,.132,.025),(.39,1.112,.029,.018)):
        g.lathe('steel',(-1.22,y,z),[(r,0),(r,h)],20)
    g.tube('steel',[(-1.22,.58,.987),(-1.158,.58,.987),(-1.139,.58,1.095)],.009)
    # Tapered leaves with a folded centre vein. Each stem has its own orientation.
    for x,y,scale in ((-.832,.393,1.),(1.443,.476,1.38)):
        r = .078*scale
        g.lathe('china',(x,y,.9),[(r*.78,0),(r*.85,.005),(r,.139),(r*1.06,.14),
                                 (r*1.06,.153),(r,.156),(r*.94,.156),(r*.94,.134)],32)
        g.lathe('walnut',(x,y,1.035),[(r*.98,0),(r*.98,.004)],24,.4)
        for i in range(33):
            a = i*2.399
            u,v = cos(a),sin(a)
            reach = (.033+.111*(i/33)**.6)*scale
            z = 1.032+(.29-.185*(i/33)+rng.uniform(-.037,.037))*scale
            start = (x+reach*.55*u,y+reach*.55*v,z-.04)
            g.tube('herb',[(x+.026*u,y+.026*v,1.033),start],[.0024,.0013],.47,n=5)
            rows = []
            for t in (0,.28,.56,.83,1):
                length = reach*.55+t*.092*scale
                w = .034*(sin(pi*t)+.01)*scale
                rows.append([(x+length*u-w*k*v,y+length*v+w*k*u,
                              z-.04+.15*t-.122*t*t+.008*abs(k)*sin(pi*t)) for k in (1,0,-1)])
            g.skin('herb',rows,tint=rng.uniform(.42,1.),closed=False)


def export_scene(output, bake=True):
    shapes = Shapes()
    shell(shapes)
    cabinets(shapes)
    range_top(shapes)
    furnishings(shapes)
    tailor(shapes)
    shapes.export(output, bake)
