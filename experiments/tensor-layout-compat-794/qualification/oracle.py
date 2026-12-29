"""Independent integer/interval oracle for this example; no native bulk claim."""
import itertools,random,json
rng=random.Random(794);U=(1<<64)-1
# model the implementation using exact integers (not running the source).
def locate(r,c,s,n,i,j):
 if not r or not c:return 0
 w=4*c
 if s<w or i>=r or j>=c:return 0
 if n<(r-1)*s+w:return 0
 return i*s+4*j+1
# Independent explicit interval geometry for small cases.
def reference(r,c,s,n,i,j):
 if r==0 or c==0:return 0
 rows=[[(y*s+4*x,y*s+4*x+4) for x in range(c)] for y in range(r)]
 if any(a[1]>b[0] for a,b in zip([z[-1] for z in rows[:-1]],[z[0] for z in rows[1:]])):return 0
 # Even a single row requires the declared stride at least its byte width.
 if rows[0][-1][1]-rows[0][0][0]>s:return 0
 if any(hi>n for row in rows for lo,hi in row):return 0
 return rows[i][j][0]+1 if i<len(rows) and j<len(rows[i]) else 0
checks=0
for r,c,s,n,i,j in itertools.product(range(5),range(5),(0,1,4,8,12,16,20),(0,1,3,4,15,16,31,63,64),(0,1,2,3,4,U),(0,1,2,3,4,U)):
 assert locate(r,c,s,n,i,j)==reference(r,c,s,n,i,j);checks+=1
# At max shape verify final interval and one-short capacity; cannot enumerate all rows.
r=c=1048576;s=4294967296;span=(r-1)*s+4*c
assert locate(r,c,s,span,r-1,c-1)+3==span
assert locate(r,c,s,span-1,0,0)==0 and locate(r,c,s,U,U,0)==0
print(json.dumps({'finite_small_geometry_cases':checks,'max_shape_checks':3,'scope':'Independent exact Python mathematical oracle, not native execution over all inputs. Actual source proved by official package and separate native fixtures/test harness.'},indent=2))
