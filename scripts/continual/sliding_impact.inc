// Tangential impulse from the local paddle material velocity, after normal impulse.
auto cross = [](V a,V b)->V {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
};
auto axis = [](V n)->V {
    double h=std::hypot(n[0],n[2]);
    return {n[2]/h,0,-n[0]/h};
};
V X=axis(n),Y=cross(n,X),X0=axis(n0),Y0=cross(n0,X0);
V surface=((next-face)+(X-X0)*dot(p-next,X)+(Y-Y0)*dot(p-next,Y)+(n-n0)*.006)*(1./dt);
V arm=n*(-.020);
V relative=v+cross(spin,arm)-surface;
V impulse=(relative-n*dot(relative,n))*(-.4);
double magnitude=sqrt(dot(impulse,impulse));
double limit_tangent=s.mu*(-(1+s.elastic)*approach);
if(magnitude>limit_tangent) impulse=impulse*(limit_tangent/magnitude);
v=v+impulse;
spin=spin+cross(arm,impulse)*(1./((2./3)*.0004));
