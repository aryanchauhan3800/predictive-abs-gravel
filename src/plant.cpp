// Offline experiment only. This four-wheel planar plant has no vehicle I/O.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
using std::max; using std::min; using std::clamp;
constexpr double g=9.81, M=1600., R=.32, I=1.45, Iz=2710., H=.52, A=1.16, B=1.54, L=A+B, W=1.58;
constexpr double toDeg=57.29577951308232;
using Row=std::array<double,12>;
using Result=std::array<double,14>;
// The peak and post-peak branches vary independently of whatever the controller believes.
double shape(double slip, double peak, double end) {
    double q=std::abs(slip)/peak;
    double scale=q<1. ? (2*q)/(1+q*q) : 1+(end-1.)*(std::abs(slip)-peak)/(1.-peak);
    return std::copysign(scale,slip);
}
struct Loop {
    double u=0, last=0, sensed=0;
    bool fired=false, applied=false;
    double update(double slip, double speed, double traveled, bool rear, double guess,
                  double grip, bool cycle, double lead, double gain) {
        // One control tick of measurement delay. No road truth, scenario or target label.
        double s=sensed;
        sensed=slip;
        if(cycle) {
            u+=(s>.20 ? -.16 : (s<.12 ? .06 : 0.));
        } else {
            u+=.34*(.16-s)-1.05*(s-last);
        }
        // A single prior adjustment near the forecast crossing. Slip feedback stays active.
        if(!fired && guess>=0 && guess+(rear?L:0)-traveled<=lead*speed) {
            fired=true;
            if(s<.25) {
                u+=gain*(.97*clamp(grip,.12,1.1)-u);
                applied=true;
            }
        }
        if(s>.32) u-=.16;
        last=s;
        u=clamp(u,0.,1.20);
        return u;
    }
};
struct Wheel {
    Loop loop;
    double omega=10./R, torque=0, target=0, one=0, two=0;
};
Result simulate(const Row &q, bool trace) {
    const double edge=q[0], asphalt=q[1], gravel=q[2], loose=q[3], guess=q[4], grip=q[5];
    const int variant=int(q[6]), cycle=int(q[7]), div=int(q[8]);
    const int delay=variant==5?1:(variant==6?2:0);
    const double dt=.01/div, speed0=q[9];
    Wheel wheels[4]; for(auto &w:wheels) w.omega=speed0/R;
    double u=speed0, v=0, yaw=0, rate=0, x=0,y=0, distance=0,time=0, de=0, decelSensor=0;
    double peakSlip=0,excess=0,locked=0,maxYaw=0,maxLat=0,maxHead=0,slipIntegral=0;
    double cross=-1, response=-1,firstAdjust=-1,maxDecel=0;
    for(int step=0;step<2000*div;step++) {
        const double speed=std::hypot(u,v), c=std::cos(yaw),s=std::sin(yaw);
        if(!std::isfinite(speed)||u<-.1||std::abs(yaw)>1.45) break;
        if(x>=edge && cross<0) cross=time;
        // Identical terminal approximation below 1 m/s. Record the resolved distance too.
        if(speed<=1.) {
            double slide=0;
            for(int i=0;i<4;i++){
                double side=(i%2==0 ? 1. : -1.);
                bool past=x-A+(i>=2?-B:A)*c-side*W*.5*s>=edge;
                double ratio=variant==1?1.-.13*side:1.;
                double mu=past ? gravel*ratio*(variant==2?1.10:.89+.06*loose) : .76*asphalt;
                slide+=mu*(i>=2?A:B)/(2*L);
            }
            double tail=speed*speed/(2*g*slide);
            return {distance+tail,time+speed/(g*slide),peakSlip,excess,locked,maxYaw,maxLat,
                    maxHead,slipIntegral/max(time,dt),distance,cross,response,firstAdjust,maxDecel};
        }
        double fx=0,fy=0,mz=0,absMean=0,worst=0,frontCommand=0,frontTorque=0;
        const double loadRatio=clamp((B+H*de/g)/L,.30,.85);
        if(step%div==0) decelSensor=de;
        double usage=clamp((B+H*decelSensor/g)/L,.30,.85);
        for(int i=0;i<4;i++) {
            Wheel &w=wheels[i];
            const bool rear=i>=2;
            const double side=i%2==0?1.:-1., ax=rear?-B:A, ay=side*W*.5;
            const double vx=u-rate*ay, vy=v+rate*ax;
            const double belt=w.omega*R;
            const double slip=clamp((vx-belt)/max({1.,std::abs(vx),belt}),-1.,1.);
            const bool on=x-A+ax*c-ay*s>=edge;
            const double mu=on?gravel*(variant==1 ? 1.-.13*side : 1.):asphalt;
            const double peak=on?(variant==2?.30:.17+.09*loose):.14;
            const double end=on?(variant==2?1.10:.89+.06*loose):.76;
            const double fz=M*g*.5*(rear?1-loadRatio:loadRatio);
            if(step%div==0) {
                const double scale=w.loop.update(slip,speed,distance,rear,guess,grip,cycle,q[10]/1000.,q[11]);
                const double cmd=scale*M*g*.5*(rear?1-usage:usage)*R;
                w.target=delay==2?w.two:(delay==1?w.one:cmd);
                w.two=w.one; w.one=cmd;
                if(w.loop.applied && firstAdjust<0)firstAdjust=time;
            }
            const double lag=variant==3?.050:(variant==4?.010:.025);
            w.torque+=clamp((w.target-w.torque)/lag,-24000.,15000.)*dt;
            if(i==0) {frontCommand=w.target;frontTorque=w.torque;}
            // Combined friction limit, reduced lateral force at high longitudinal slip.
            double f=-mu*fz*shape(slip,peak,end);
            double lateral=-fz*9.*vy/max(1.,std::abs(vx))*(1.-std::abs(slip));
            double bound=mu*fz*max(1.,end);
            double force2=f*f+lateral*lateral;
            if(force2>bound*bound) {
                double factor=bound/std::sqrt(force2);
                lateral*=factor;
                f*=factor;
            }
            w.omega=max(0.,w.omega+dt*(-R*f-w.torque)/I);
            fx+=f;fy+=lateral;mz+=ax*lateral-ay*f;
            absMean+=.25*std::abs(slip);
            worst=max(worst,slip);
        }
        double a=-fx/M;
        if(response<0 && a>=.25*g)response=time;
        maxDecel=max(maxDecel,a);
        de+=dt*(a-de)/.035;
        if(trace && step%div==0){
            std::array<double,10> row{time,distance,speed,worst,frontCommand,frontTorque,a,rate*toDeg,y,yaw*toDeg};
            std::fwrite(row.data(),sizeof(double),row.size(),stdout);
        }
        double du=fx/M+rate*v,dv=fy/M-rate*u;
        x+=(u*c-v*s)*dt;y+=(u*s+v*c)*dt;
        distance+=speed*dt;
        u+=du*dt;v+=dv*dt;
        yaw+=rate*dt;rate+=mz/Iz*dt;
        maxLat=max(maxLat,std::abs(y)); maxYaw=max(maxYaw,std::abs(rate)*toDeg);
        maxHead=max(maxHead,std::abs(yaw)*toDeg);
        peakSlip=max(peakSlip,worst);slipIntegral+=absMean*dt;
        excess+=(worst>.30)*dt;locked+=(worst>=.95)*dt;
        time+=dt;
    }
    std::fprintf(stderr,"Unresolved stop at edge %.3f, asphalt %.3f, gravel %.3f\n",edge,asphalt,gravel);
    std::exit(8);
}
int main(int argc,char**argv) {
    bool trace=argc>1;
    Row input;
    while(std::fread(input.data(),sizeof(double),input.size(),stdin)==input.size()) {
        auto out=simulate(input,trace);
        if(!trace)std::fwrite(out.data(),sizeof(double),out.size(),stdout);
    }
    return std::ferror(stdin)||std::ferror(stdout);
}