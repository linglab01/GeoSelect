library(grid)
library(jsonlite)
args<-commandArgs(trailingOnly=FALSE)
setwd(dirname(normalizePath(sub('^--file=','',grep('^--file=',args,value=TRUE)[1]))))
cases<-fromJSON('qualitative/cases.json')
dir.create('figures',showWarnings=FALSE)
font<-'Times New Roman';pdfFonts('Times New Roman'=pdfFonts('Times')[[1]])
cols<-c('#C6C6C6','#277DA8','#E6A23C')
fixcols<-c('#DDDDDD','#008B8B','#8E4585','#DAA520')
txt<-function(s,x,y,size=8,bold=FALSE,just='centre')grid.text(s,x,y,just=just,gp=gpar(fontfamily=font,fontsize=size,fontface=if(bold)'bold' else 'plain',col='black'))
project<-function(d){
 xyz<-as.matrix(d[,c('x','y','z')]);theta<-pi/4;phi<-pi/6
 u<-xyz[,1]*cos(theta)-xyz[,2]*sin(theta)
 v<--xyz[,1]*sin(theta)*sin(phi)-xyz[,2]*cos(theta)*sin(phi)+xyz[,3]*cos(phi)
 depth<-xyz[,1]*sin(theta)*cos(phi)+xyz[,2]*cos(theta)*cos(phi)+xyz[,3]*sin(phi)
 span<-max(diff(range(u)),diff(range(v)));stopifnot(span>0)
 list(u=.5+(u-mean(range(u)))/span*.87,v=.5+(v-mean(range(v)))/span*.87,order=order(depth))
}
draw<-function(){
 grid.newpage();left<-.12;right<-.985;w<-(right-left)/6
 labels<-c('(a) Input','(b) Ground Truth','(c) Native','(d) Geometry','(e) GeoSelect','(f) Correction map')
 for(j in 1:6)txt(labels[j],left+(j-.5)*w,.965,8,TRUE)
 panelbounds<-list();groups<-list()
 for(row in 1:3){
  d<-read.csv(sprintf('qualitative/points_case_%d.csv',row));stopifnot(nrow(d)==4096)
  top<-.90-(row-1)*.27;bottom<-top-.225
  title<-c('Geometry\nsuccess','Selective\nsuccess','Failure')[row]
  txt(title,.058,(top+bottom)/2+.032,8,TRUE)
  txt(sprintf('S%d/%d',cases$fold[row],cases$episode_number[row]),.058,(top+bottom)/2-.02,7)
  txt(sprintf('G net %+d\nS net %+d',cases$geometry_net[row],cases$net_rescue[row]),.058,(top+bottom)/2-.065,7)
  group<-character()
  for(j in 1:6){
   x0<-left+(j-1)*w+.004;x1<-left+j*w-.004
   id<-paste(row,j,sep='_');group<-c(group,id)
   panelbounds[[length(panelbounds)+1]]<-list(id=id,bbox_pt=c(x0*170/25.4*72,(1-top)*180/25.4*72,x1*170/25.4*72,(1-bottom)*180/25.4*72))
   for(cloud in 0:1){
    q<-d[d$cloud==cloud,];pr<-project(q);ord<-pr$order
    yy<-if(cloud==0) bottom+(top-bottom)*.54 else bottom
    hh<-(top-bottom)*.46
    pushViewport(viewport(x=x0,y=yy,width=x1-x0,height=hh,just=c('left','bottom')))
    if(j==1){cc<-rgb(pmin(1,pmax(0,q$r)),pmin(1,pmax(0,q$g)),pmin(1,pmax(0,q$b)))}else if(j==6){cc<-fixcols[q$correction+1]}else{field<-c('GT','Native','Geometry','GeoSelect')[j-1];cc<-cols[q[[field]]+1]}
    grid.points(pr$u[ord],pr$v[ord],pch=16,size=unit(.32,'mm'),gp=gpar(col=cc[ord]))
    if(j==6){changed<-which(q$correction>0);if(length(changed))grid.points(pr$u[changed],pr$v[changed],pch=1,size=unit(1.0,'mm'),gp=gpar(col=cc[changed],lwd=.7))}
    if(j==1)txt(paste0('q',cloud+1),.02,.92,6,just='left')
    popViewport()
   }
  }
  groups[[row]]<-group
 }
 # All three selected episodes use the same frozen class pair: beam / board.
 txt('Semantic labels',.13,.071,7,TRUE,just='left')
 for(i in 1:3){x<-.32+(i-1)*.20;grid.rect(x,.071,width=.008,height=.007,gp=gpar(fill=cols[i],col=cols[i]));txt(c('Background','Beam','Board')[i],x+.017,.071,7,just='left')}
 txt('Correction map',.13,.037,7,TRUE,just='left')
 for(i in 1:4){x<-.32+(i-1)*.16;grid.rect(x,.037,width=.008,height=.007,gp=gpar(fill=fixcols[i],col=fixcols[i]));txt(c('Unchanged','Rescue','Damage','Other selected')[i],x+.012,.037,6.5,just='left')}
 txt('Two query clouds shown separately; identical projection, crop and label colors across each row.',.55,.012,6.5)
 write_json(list(schema_version=1,backend='R grid',figure=list(width_pt=170/25.4*72,height_pt=180/25.4*72),panels=panelbounds,row_groups=groups,column_groups=lapply(1:6,function(j)paste(1:3,j,sep='_')),exemptions=list()),'figures/figure3.alignment-layout.json',auto_unbox=TRUE,pretty=TRUE)
}
grDevices::pdf('figures/Figure3_Qualitative.pdf',width=170/25.4,height=180/25.4,family='Times',useDingbats=FALSE);draw();dev.off()
svglite::svglite('figures/Figure3_Qualitative.svg',width=170/25.4,height=180/25.4);draw();dev.off()
png('figures/Figure3_Qualitative.png',width=170/25.4,height=180/25.4,units='in',res=600,type='cairo',bg='white');draw();dev.off()
pdftools::pdf_convert('figures/Figure3_Qualitative.pdf',format='png',dpi=140,filenames='figures/preview.png')
cat('FIGURE3_RENDERED=TRUE\n')
