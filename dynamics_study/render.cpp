// Mesh buffer for motion replay. Coordinates in pixel space, positive z points away from camera.
#include <algorithm>
#include <cmath>
#include <vector>
struct P{float x,y,z,c[3];};
extern "C" void draw(int w,int n,int m,const float*vertices,const int* faces,const float* M,
 const float* color,unsigned char *pixels,float*depth,unsigned char*owners){
 std::vector<P> p(n);
 for(int i=0;i<n;i++){
    auto v=vertices+8*i;auto a=M+12*int(v[6]);P& q=p[i];
    auto mul=[&](int j){return a[j]*v[0]+a[j+1]*v[1]+a[j+2]*v[2]+a[j+3];};
    q.z=mul(8); q.x=mul(0)/q.z; q.y=mul(4)/q.z;
    float s=std::clamp(.74f+.43f*(v[3]*a[0]/w*-.16f+v[4]*a[1]/w*-.16f+v[5]*a[2]/w*-.16f
         - (v[3]*a[4]+v[4]*a[5]+v[5]*a[6])/w*.45f
         -(v[3]*a[8]+v[4]*a[9]+v[5]*a[10])*.17f),.39f,1.19f);
    for(int j=0;j<3;j++)q.c[j]=s*color[i*3+j];
 }
 for(int t=0;t<m;t++){
    auto f=faces+3*t;auto &a=p[f[0]],&b=p[f[1]],&c=p[f[2]];
    if(a.z<.1||b.z<.1||c.z<.1)continue;
    int xl=std::max(0,int(std::ceil(std::min({a.x,b.x,c.x})))), xr=std::min(w-1,int(std::floor(std::max({a.x,b.x,c.x}))));
    int yl=std::max(0,int(std::ceil(std::min({a.y,b.y,c.y})))), yr=std::min(w-1,int(std::floor(std::max({a.y,b.y,c.y}))));
    if(xl>xr||yl>yr)continue;
    float X=b.x-a.x,Y=b.y-a.y,U=c.x-a.x,V=c.y-a.y,det=X*V-Y*U;
    if(std::abs(det)<1e-7f)continue;
    float inv=1.f/det;
    for(int y=yl;y<=yr;y++) for(int x=xl;x<=xr;x++){
        float u=((x-a.x)*V-(y-a.y)*U)*inv,v=((y-a.y)*X-(x-a.x)*Y)*inv,l=1-u-v;
        if(std::min({u,v,l})<-.00001f)continue;
        u/=b.z;v/=c.z;l/=a.z;float z=1/(l+u+v);int i=y*w+x;
        if(z>=depth[i])continue;
        depth[i]=z;owners[i]=vertices[8*f[0]+6];
        for(int j=0;j<3;j++)pixels[3*i+j]=std::clamp(z*(l*a.c[j]+u*b.c[j]+v*c.c[j]),0.f,255.f);
    }
 }
}
// Project each source pixel's visible surface point into the next view.
extern "C" void project(int w,int s,const float* H,const float* dep,const unsigned char* id,const float* ns,const unsigned char* ni,float* uv,unsigned char* vis){
 int W=w*s;
 for(int y=0;y<w;y++)for(int x=0;x<w;x++){
    int p=y*w+x,xx=x*s+s/2,yy=y*s+s/2,i=yy*W+xx;
    if(!id[i])continue;
    const float*a=H+16*id[i];float z=dep[i];
    auto mul=[&](int j){return (a[j]*xx+a[j+1]*yy+a[j+2])*z+a[j+3];};
    float d=mul(8);float X=mul(0)/d,Y=mul(4)/d;
    uv[p*2]=(X-xx)/s;uv[p*2+1]=(Y-yy)/s;
    int r=int(std::floor(X+.5f)),t=int(std::floor(Y+.5f));
    if(r<0||t<0||r>=W||t>=W||d<=0)continue;
    int q=t*W+r;
    vis[p]=ni[q]==id[i] && std::abs(ns[q]-d)<.015;
 }
}
