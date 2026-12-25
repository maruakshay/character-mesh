"""OpenGL 3.3 renderer (works on macOS, Windows and Linux)."""
import math

import moderngl
import numpy as np

from .facemesh import N as FACE_VERTS, TRIANGLES
from .mathx import look_at, norm, ortho, perspective

LIGHTS = 8
COMMON = '''#version 330
#define PI 3.14159265
uniform mat4 view_proj, light_vp; uniform vec3 eye, sun_dir, sun_color, sky_up, sky_down, fog_color; uniform float fog, time, power;
uniform vec4 lamp_pos[8]; uniform vec3 lamp_color[8]; uniform sampler2DShadow shadow;
float hash(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
vec3 brdf(vec3 n, vec3 v, vec3 l, vec3 alb, float ro, float me){
  vec3 h=normalize(l+v); float nl=max(dot(n,l),0.), nv=max(dot(n,v),.02), nh=max(dot(n,h),0.), a=max(ro*ro,.02), a2=a*a;
  float d=a2/(PI*pow(nh*nh*(a2-1.)+1.,2.)), k=(ro+1.)*(ro+1.)/8., g=1./((nl*(1.-k)+k)*(nv*(1.-k)+k)*4.);
  vec3 f0=mix(vec3(.04),alb,me), f=f0+(1.-f0)*pow(1.-max(dot(h,v),0.),5.);
  return ((1.-me)*alb/PI+min(d*g,6.)*f)*nl; }
vec3 haze(vec3 c, vec3 w){ float d=length(w-eye); return mix(fog_color,c,exp(-pow(d*fog,1.5))); }
'''
SHADE = '''float shade(vec3 w, vec3 n){
  vec4 q=light_vp*vec4(w+n*.018,1); vec3 c=q.xyz*.5+.5; if(any(greaterThan(c,vec3(1)))||any(lessThan(c,vec3(0)))) return 1.;
  float s=0., a=hash(gl_FragCoord.xy)*6.283; for(int i=0;i<12;i++){ float r=sqrt((float(i)+.5)/12.)*.0021, t=float(i)*2.39996+a; s+=texture(shadow,vec3(c.xy+r*vec2(cos(t),sin(t)),c.z-.0012)); } return s/12.; }
'''
SCENE_VS = COMMON + '''
in vec3 in_pos, in_nrm, in_col; in vec4 in_mat; in float in_ao; 
#ifdef SKIN
in uvec4 in_joint; in vec4 in_weight; uniform mat4 bones[40];
#endif
uniform mat4 model; out vec3 w, n, col; out vec4 mt; out float ao;
void main(){ mat4 m=model;
#ifdef SKIN
  m=bones[in_joint.x]*in_weight.x+bones[in_joint.y]*in_weight.y+bones[in_joint.z]*in_weight.z+bones[in_joint.w]*in_weight.w;
#endif
  vec4 p=m*vec4(in_pos,1); w=p.xyz; n=mat3(m)*in_nrm; col=in_col; mt=in_mat; ao=in_ao; gl_Position=PROJ*p; }'''
SCENE_FS = COMMON + SHADE + '''
in vec3 w, n, col; in vec4 mt; in float ao; uniform vec3 skin, rim; uniform float lift; out vec4 frag;
void main(){
  vec3 N=normalize(n), V=normalize(eye-w), alb=col; float ro=mt.x, me=mt.y, glow=mt.z; int fl=int(mt.w+.5);
  if(fl==1) alb=skin;
  if(fl==3){ vec2 q=w.xz*3.; N=normalize(N+vec3(sin(q.x*1.7+time*1.3)+sin(q.y*2.3-time),0,cos(q.y*1.9+time*1.1)+cos(q.x*2.9-time*.7))*.05); }
  if(dot(N,V)<0.) N=-N;
  float occ=ao*ao*.35+ao*.65;
  vec3 c=sun_color*brdf(N,V,sun_dir,alb,ro,me)*shade(w,N)*PI;
  vec3 amb=mix(sky_down,sky_up,N.y*.5+.5); vec3 R=reflect(-V,N); vec3 env=mix(sky_down,sky_up,smoothstep(-.3,.5,R.y))*(1.+ (1.-ro)*smoothstep(.55,.9,R.y)*1.2);
  vec3 f0=mix(vec3(.04),alb,me); c+=(alb*(1.-me)*amb+env*(f0+(1.-f0)*pow(1.-max(dot(N,V),0.),5.)*(1.-ro))*(1.-ro*.6))*occ;
  for(int i=0;i<8;i++){ vec3 d=lamp_pos[i].xyz-w; float r=lamp_pos[i].w; if(r<=0.) continue; float k=length(d); float at=pow(max(1.-pow(k/r,4.),0.),2.)/(k*k+.12); c+=lamp_color[i]*brdf(N,V,d/k,alb,ro,me)*at*PI*mix(1.,occ,.6); }
  c+=rim*pow(1.-max(dot(N,V),0.),3.)*lift*(.35+.65*max(N.y*.5+.5,0.));
  if(glow>0.) c+=alb*glow*(fl==2? .75+power*2.2+.12*sin(time*2.+w.x*3.) : 1.);
  frag=vec4(haze(c,w),1); }'''
FACE_VS = COMMON + '''
in vec3 in_pos, in_nrm; in vec2 in_uv; in float in_a; uniform mat4 model; out vec3 w,n; out vec2 uv; out float a;
void main(){ vec4 p=model*vec4(in_pos,1); w=p.xyz; n=mat3(model)*in_nrm; uv=in_uv; a=in_a; gl_Position=PROJ*p; }'''
FACE_FS = COMMON + SHADE + '''
in vec3 w,n; in vec2 uv; in float a; uniform sampler2D cam; uniform vec3 skin; uniform float wire; out vec4 frag;
void main(){
  vec3 N=normalize(n), V=normalize(eye-w), t=pow(texture(cam,uv).rgb,vec3(2.2));
  // The camera picture already has light in it, so scene light is only partly applied.
  vec3 l=sun_color*max(dot(N,sun_dir)*.75+.25,0.)*mix(.45,1.,shade(w,N))+mix(sky_down,sky_up,N.y*.5+.5);
  for(int i=0;i<8;i++){ vec3 d=lamp_pos[i].xyz-w; float r=lamp_pos[i].w; if(r<=0.) continue; float k=length(d); l+=lamp_color[i]*max(dot(N,d/k)*.7+.3,0.)*pow(max(1.-pow(k/r,4.),0.),2.)/(k*k+.12); }
  float g=dot(l,vec3(.33)); l=mix(l,vec3(g),.45); l=l/(1.+g*.45)*1.32;
  vec3 c=t*mix(vec3(.95),l,.62);
  c+=sun_color*brdf(N,V,sun_dir,vec3(0),.42,0.)*.5;
  c=mix(c,vec3(.2,1.,.8)*1.6,wire);
  frag=vec4(haze(c,w),smoothstep(0.,1.,a)); }'''
SKY_VS = '#version 330\nout vec2 p; void main(){ p=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.; gl_Position=vec4(p,.99999,1); }'
SKY_FS = COMMON + '''
in vec2 p; uniform mat4 inv_vp; uniform vec3 top, horizon, ground; uniform float stars, glow_size; uniform vec3 glow_color, glow_dir; out vec4 frag;
void main(){ vec4 q=inv_vp*vec4(p,1,1); vec3 d=normalize(q.xyz/q.w-eye);
  vec3 c=mix(horizon,top,pow(clamp(d.y,0.,1.),.55)); c=mix(c,ground,smoothstep(0.,-.12,d.y));
  float s=max(dot(d,glow_dir),0.); c+=glow_color*(pow(s,glow_size)*1.4+smoothstep(.9992,.9996,s)*2.);
  if(stars>0.){ vec2 g=vec2(atan(d.x,-d.z)*90.,d.y*110.); vec2 id=floor(g); float h=hash(id); vec2 o=fract(g)-.5-(vec2(hash(id+7.),hash(id+3.))-.5)*.7; c+=stars*step(.90,h)*smoothstep(.10,.0,length(o))*(.6+.4*sin(time*2.+h*90.))*smoothstep(-.02,.2,d.y)*vec3(.9,.95,1.1)*(1.+4.*step(.985,h)); }
  frag=vec4(c,1); }'''
DUST_VS = COMMON + '''
in vec3 in_pos; in vec4 in_col; in float in_size; uniform float scale; out vec4 col; void main(){ gl_Position=view_proj*vec4(in_pos,1); gl_PointSize=clamp(in_size*scale/gl_Position.w,1.,220.); col=in_col; }'''
DUST_FS = '#version 330\nin vec4 col; out vec4 frag; void main(){ float d=length(gl_PointCoord-.5)*2.; float a=pow(max(1.-d,0.),2.); frag=vec4(col.rgb*a*col.a+vec3(smoothstep(.35,.0,d))*col.a*dot(col.rgb,vec3(.33))*.6,0); }'
POST_VS = '#version 330\nout vec2 uv; void main(){ uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(uv*2.-1.,0,1); }'
BLUR_FS = '''#version 330
in vec2 uv; uniform sampler2D tex; uniform vec2 dir; uniform float cut; out vec4 frag;
void main(){ vec3 c=vec3(0); float s=0.; for(int i=-6;i<=6;i++){ float w=exp(-float(i*i)/12.); vec3 t=min(texture(tex,uv+dir*float(i)).rgb,vec3(12)); if(cut>0.){ float b=max(t.r,max(t.g,t.b)); t*=max(b-cut,0.)/max(b,1e-4);} c+=t*w; s+=w; } frag=vec4(c/s,1); }'''
FINAL_FS = '''#version 330
in vec2 uv; uniform sampler2D hdr, b1, b2, overlay; uniform float exposure, vignette, fade, flash; uniform vec3 flash_color; out vec4 frag;
vec3 neutral(vec3 c){ float s=.76,d=.15; float x=min(c.r,min(c.g,c.b)); float o=x<.08? x-6.25*x*x : .04; c-=o; float p=max(c.r,max(c.g,c.b)); if(p<s) return c; float q=1.-s; float np=1.-q*q/(p+q-s); c*=np/p; float g=1.-1./(d*(p-np)+1.); return mix(c,vec3(np),g); }
void main(){ vec3 c=texture(hdr,uv).rgb+texture(b1,uv).rgb*.55+texture(b2,uv).rgb*.65; c=neutral(c*exposure+flash_color*flash*.35);
  c=pow(max(c,0.),vec3(1./2.2)); float l=dot(c,vec3(.3,.59,.11)); c=mix(vec3(l),c,1.08);
  vec2 q=uv-.5; c*=1.-vignette*dot(q,q)*1.5; c*=fade; vec4 o=texture(overlay,vec2(uv.x,1.-uv.y)); c=mix(c,o.rgb,o.a);
  c+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5)-.5)/255.; frag=vec4(c,1); }'''
BLIT_FS = '#version 330\nin vec2 uv; uniform sampler2D tex; uniform float flip; out vec4 frag; void main(){ frag=vec4(texture(tex,vec2(uv.x,flip>.5?1.-uv.y:uv.y)).rgba); }'


class Mesh:
    """GPU copy of one mesh from an .npz file."""

    def __init__(self, r, z, name):
        v = z['v_' + name].astype('f4'); ao = z['a_' + name].astype('f4')[:, None] / 255
        ctx = r.ctx
        self.vbo = ctx.buffer(np.concatenate([v, ao], 1).astype('f4').tobytes())
        self.ibo = ctx.buffer(z['i_' + name].astype('u4').tobytes())
        self.lo, self.hi = v[:, :3].min(0), v[:, :3].max(0)
        lay = [(self.vbo, '3f 3f 3f 4f 1f', 'in_pos', 'in_nrm', 'in_col', 'in_mat', 'in_ao')]
        dlay = [(self.vbo, '3f 44x', 'in_pos')]
        self.skinned = 'j_' + name in z
        if self.skinned:
            b = ctx.buffer(z['j_' + name].astype('u1').tobytes()), ctx.buffer(z['w_' + name].astype('f4').tobytes())
            extra = [(b[0], '4u1', 'in_joint'), (b[1], '4f', 'in_weight')]; lay += extra; dlay += extra
        k = 'skin' if self.skinned else 'solid'
        self.vao = ctx.vertex_array(r.prog[k], lay, self.ibo)
        self.depth = ctx.vertex_array(r.prog[k + '_depth'], dlay, self.ibo)
        self.k = k

    def release(self):
        for o in (self.vao, self.depth, self.vbo, self.ibo): o.release()


def put(p, **k):
    """Set uniforms, ignoring any that a shader does not use."""
    for n, v in k.items():
        if n not in p: continue
        if isinstance(v, np.ndarray):
            v = np.swapaxes(v, -1, -2) if v.shape[-2:] == (4, 4) else v
            p[n].write(np.ascontiguousarray(v, 'f4').tobytes())
        else: p[n].value = v


class Renderer:
    def __init__(self, ctx, size):
        self.ctx = ctx; self.prog = {}
        for k, d in (('solid', ''), ('skin', '#define SKIN\n')):
            src = SCENE_VS.replace('#version 330\n', '#version 330\n' + d)
            self.prog[k] = ctx.program(src.replace('PROJ', 'view_proj'), SCENE_FS)
            self.prog[k + '_depth'] = ctx.program(src.replace('PROJ', 'light_vp'), '#version 330\nvoid main(){}')
        self.prog['face'] = ctx.program(FACE_VS.replace('PROJ', 'view_proj'), FACE_FS)
        self.prog['sky'] = ctx.program(SKY_VS, SKY_FS); self.prog['dust'] = ctx.program(DUST_VS, DUST_FS)
        for k, f in (('blur', BLUR_FS), ('final', FINAL_FS), ('blit', BLIT_FS)): self.prog[k] = ctx.program(POST_VS, f)
        self.quad = {k: ctx.vertex_array(self.prog[k], []) for k in ('sky', 'blur', 'final', 'blit')}
        self.shadow = ctx.depth_texture((2048, 2048)); self.shadow.compare_func = '<='; self.shadow.repeat_x = self.shadow.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow)
        self.face_vbo = ctx.buffer(reserve=FACE_VERTS * 36, dynamic=True)
        self.face_vao = ctx.vertex_array(self.prog['face'], [(self.face_vbo, '3f 3f 2f 1f', 'in_pos', 'in_nrm', 'in_uv', 'in_a')], ctx.buffer(TRIANGLES.tobytes()))
        self.cam = None
        self.dust_vbo = ctx.buffer(reserve=4000 * 32, dynamic=True)
        self.dust_vao = ctx.vertex_array(self.prog['dust'], [(self.dust_vbo, '3f 4f 1f', 'in_pos', 'in_col', 'in_size')])
        self.size = None; self.resize(size)

    def resize(self, size):
        if size == self.size: return
        c, self.size = self.ctx, size
        for o in getattr(self, 'targets', []): o.release()
        w, h = size
        mc, md = c.renderbuffer(size, 4, samples=4, dtype='f2'), c.depth_renderbuffer(size, samples=4)
        self.ms = c.framebuffer([mc], md)
        self.hdr = c.texture(size, 4, dtype='f2'); self.hdr_fbo = c.framebuffer([self.hdr])
        self.out = c.texture(size, 4); self.out_fbo = c.framebuffer([self.out])
        self.b = []
        for d in (4, 16):
            pair = []
            for _ in (0, 1):
                t = c.texture((w // d, h // d), 4, dtype='f2'); t.repeat_x = t.repeat_y = False; pair.append((t, c.framebuffer([t])))
            self.b.append(pair)
        self.overlay = c.texture(size, 4); self.overlay.write(bytes(w * h * 4))

        self.targets = [mc, md, self.ms, self.hdr, self.hdr_fbo, self.out, self.out_fbo, self.overlay, *[x for p in self.b for q in p for x in q]]

    def upload_camera(self, rgb):
        h, w = rgb.shape[:2]
        if self.cam is None or self.cam.size != (w, h):
            self.cam = self.ctx.texture((w, h), 3, alignment=1); self.cam.repeat_x = self.cam.repeat_y = False
        self.cam.write(np.ascontiguousarray(rgb).tobytes())

    def upload_face(self, mesh):
        self.face_vbo.write(mesh.vertices().tobytes())

    def draw(self, env, view, items, body=None, bones=None, face=None, skin=(.5, .3, .2), dust=None, wire=False, power=0., fade=1., flash=0., time=0., focus=(0, 1, 0)):
        """env: place lighting. view: dict(eye, at, fov). items: list of (Mesh, 4x4 model)."""
        c, (w, h) = self.ctx, self.size
        vp = perspective(view['fov'], w / h, .08, 120) @ look_at(view['eye'], view['at'])
        sd = norm(env['sun']); f = np.asarray(focus, float)
        lv = ortho(6.5, .5, 40) @ look_at(f + sd * 18, f, (0, 1, 0) if abs(sd[1]) < .95 else (0, 0, 1))
        lamps = (env.get('lamps') or [])[:LIGHTS]
        lp, lc = np.zeros((LIGHTS, 4)), np.zeros((LIGHTS, 3))
        for i, (p, col, r) in enumerate(lamps): lp[i], lc[i] = (*p, r), col
        u = dict(view_proj=vp, light_vp=lv, eye=tuple(view['eye']), sun_dir=tuple(sd), sun_color=tuple(env['sun_color']), sky_up=tuple(env['sky_up']), sky_down=tuple(env['sky_down']),
                 fog_color=tuple(env['fog_color']), fog=env['fog'], time=time, power=power, lamp_pos=lp, lamp_color=lc, shadow=1, skin=tuple(skin), rim=tuple(env.get('rim', (.3, .35, .45))))
        c.enable(moderngl.DEPTH_TEST); c.disable(moderngl.BLEND | moderngl.CULL_FACE); c.depth_func = '<'
        self.shadow_fbo.use(); self.shadow_fbo.clear(depth=1.)
        for k in ('solid_depth', 'skin_depth'): put(self.prog[k], light_vp=lv)
        if bones is not None:
            put(self.prog['skin'], bones=bones); put(self.prog['skin_depth'], bones=bones)
        for m, mat in items: put(self.prog['solid_depth'], model=mat); m.depth.render()
        if body: body.depth.render()
        self.ms.use(); self.ms.clear(*env['fog_color'], 1, depth=1.); self.shadow.use(1)
        for k in ('solid', 'skin', 'face', 'sky'): put(self.prog[k], **u)
        put(self.prog['solid'], lift=0.); put(self.prog['skin'], lift=1.)
        for m, mat in items: put(self.prog['solid'], model=mat); m.vao.render()
        if body: body.vao.render()
        c.depth_func = '<='
        s = env['sky']
        put(self.prog['sky'], inv_vp=np.linalg.inv(vp), top=tuple(s['top']), horizon=tuple(s['horizon']), ground=tuple(s['ground']), stars=s.get('stars', 0.), glow_color=tuple(s.get('glow', (0, 0, 0))), glow_size=s.get('glow_size', 40.), glow_dir=tuple(norm(s.get('glow_dir', env['sun']))))
        self.quad['sky'].render(vertices=3)
        c.depth_func = '<'
        if face is not None and self.cam is not None:
            c.enable(moderngl.BLEND); c.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            self.cam.use(0); put(self.prog['face'], model=face, cam=0, wire=0.); self.face_vao.render()
            if wire:
                c.depth_func = '<='; c.wireframe = True; put(self.prog['face'], wire=.8); self.face_vao.render(); c.wireframe = False
        if dust is not None and len(dust):
            d = np.asarray(dust, 'f4')[:4000]; self.dust_vbo.write(d.tobytes())
            c.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE); c.blend_func = moderngl.ONE, moderngl.ONE
            self.ms.depth_mask = False
            put(self.prog['dust'], view_proj=vp, scale=h / math.tan(view['fov'] / 2) / 2); self.dust_vao.render(moderngl.POINTS, vertices=len(d))
            self.ms.depth_mask = True
        c.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        c.copy_framebuffer(self.hdr_fbo, self.ms)
        src, cut = self.hdr, 1.05
        for pair, spread in zip(self.b, (1., 1.3)):
            (t0, f0), (t1, f1) = pair
            f0.use(); src.use(0); put(self.prog['blur'], tex=0, dir=(spread / t0.width, 0.), cut=cut); self.quad['blur'].render(vertices=3)
            f1.use(); t0.use(0); put(self.prog['blur'], dir=(0., spread / t0.height), cut=0.); self.quad['blur'].render(vertices=3)
            src, cut = t1, 0.
        self.out_fbo.use()
        self.hdr.use(0); self.b[0][1][0].use(2); self.b[1][1][0].use(3); self.overlay.use(4)
        put(self.prog['final'], hdr=0, b1=2, b2=3, overlay=4, exposure=env.get('exposure', 1.), vignette=.42, fade=fade, flash=flash, flash_color=tuple(env.get('flash', (.6, .9, 1.))))
        self.quad['final'].render(vertices=3)

    def read(self):
        """The finished picture as RGB, top row first."""
        w, h = self.size
        return np.frombuffer(self.out_fbo.read(components=3, alignment=1), np.uint8).reshape(h, w, 3)[::-1]

    def blit(self, target, tex, rect, flip=False, blend=False):
        """Copy a texture to a rectangle (x, y, w, h) of the window, y from the bottom."""
        target.use(); target.viewport = rect; tex.use(0)
        if blend: self.ctx.enable(moderngl.BLEND); self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        put(self.prog['blit'], tex=0, flip=float(flip)); self.quad['blit'].render(vertices=3)
        self.ctx.disable(moderngl.BLEND)
