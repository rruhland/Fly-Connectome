// CL1764. Quantization of a change to a live action.
// Values are continuous requested increments in encoder counts.
struct Residue {
    A saved{};
    double increment(int i,int policy,double active,double entry,double lo,double hi) {
        const auto nearest=[](double x){return std::floor(x+.5);};
        double initial=clamp(entry,lo,hi),current=clamp(active,lo,hi);
        if(policy==5){
            double goal=clamp(current+saved[i],lo,hi);
            double result=nearest(goal);
            saved[i]=goal-result;
            return result;
        }
        double start=nearest(initial);
        double revision=clamp(current-initial+saved[i],lo-start,hi-start);
        double change=nearest(revision);
        if(policy==4) saved[i]=revision-change;
        return start+change;
    }
};
