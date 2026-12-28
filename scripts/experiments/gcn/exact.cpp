// Enumerate earliest schedules in chronological order. A fixed set of local
// processor orders has a unique earliest schedule, so no optimum is lost.
#include <algorithm>
#include <array>
using namespace std;
struct Search {
 int n,*w,*d,*out,*times,best=1000000000;
 int x[12]{},start[12]{},end[12]{},free_at[4]{},tail[12]{},req[12]{};
 int dur[4]={1386,990,770,630};
 int rate[4][4]={{0,2,1,3},{2,0,3,1},{1,3,0,2},{3,1,2,0}};
 void visit(int mask,int last,int tie,int T){
  if(T>=best)return;
  if(mask==(1<<n)-1){
   best=T;copy(x,x+n,out);copy(start,start+n,times);return;
  }
  for(int i=0;i<n;i++){
   if(mask>>i&1 || (req[i]&mask)!=req[i]) continue;
   for(int p=3;p>=0;p--){
    int old=free_at[p],a=old;
    for(int j=0;j<i;j++)if(d[i*n+j]){
      int q=x[j];
      a=max(a,end[j]+(q==p?0:d[i*n+j]*1386/rate[q][p]));
    }
    if(a<last || (a==last && i<tie))continue;
    int b=a+w[i]*dur[p];
    if(b+tail[i]>=best)continue;
    x[i]=p;start[i]=a;free_at[p]=end[i]=b;
    visit(mask|(1<<i),a,i,max(T,b));free_at[p]=old;
   }
  }
 }
};
extern "C" int solve(int n,int*w,int*d,int*x,int*t){
 if(n<1||n>12)return -1;
 Search s{n,w,d,x,t};
 for(int i=n-1;i>=0;i--)for(int j=0;j<i;j++)if(d[i*n+j]){
   s.req[i]|=1<<j;s.tail[j]=max(s.tail[j],s.tail[i]+630*w[i]);
 }
 s.visit(0,0,-1,0);return s.best;
}
