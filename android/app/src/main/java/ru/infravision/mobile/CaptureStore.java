package ru.infravision.mobile;

import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import android.graphics.Bitmap;
import android.util.AtomicFile;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.zip.*;

final class CaptureStore extends SQLiteOpenHelper {
    static final String HEADER = "photo_uuid,long,lat,compass,date,user\r\n";
    final File root, photos;
    static final class Shot {
        final String uuid, date, user, scope;
        final Double lat, lon, accuracy;
        final Double compass;
        final boolean sent;
        Shot(String uuid, Double lat, Double lon, Double accuracy, Double compass, String date, String user, String scope, boolean sent) {
            this.uuid=uuid; this.lat=lat; this.lon=lon; this.accuracy=accuracy; this.compass=compass; this.date=date; this.user=user; this.scope=scope; this.sent=sent;
        }
        boolean hasLocation(){return lat!=null&&lon!=null;}
        String filename(){ return "photo_"+uuid+".png"; }
    }
    CaptureStore(Context c) { super(c,"captures.sqlite3",null,2); root=new File(c.getFilesDir(),"capture"); photos=new File(root,"photos"); if(!photos.isDirectory()&&!photos.mkdirs()) throw new IllegalStateException("Не удалось создать папку фотографий"); }
    @Override public void onCreate(SQLiteDatabase d){ d.execSQL("CREATE TABLE shots(uuid TEXT PRIMARY KEY,lat REAL,lon REAL,accuracy REAL,compass REAL,date TEXT NOT NULL,user TEXT NOT NULL,scope TEXT NOT NULL,sent INTEGER NOT NULL DEFAULT 0 CHECK(sent IN (0,1)))"); d.execSQL("CREATE INDEX ix_queue ON shots(scope,sent,date)"); }
    @Override public void onUpgrade(SQLiteDatabase d,int a,int b){
        if(a==1&&b==2){
            d.execSQL("ALTER TABLE shots RENAME TO shots_v1");
            d.execSQL("DROP INDEX ix_queue");
            onCreate(d);
            d.execSQL("INSERT INTO shots(uuid,lat,lon,accuracy,compass,date,user,scope,sent) SELECT uuid,lat,lon,accuracy,compass,date,user,scope,sent FROM shots_v1");
            d.execSQL("DROP TABLE shots_v1");
        }else throw new IllegalStateException("Unexpected schema version");
    }
    synchronized void save(Shot s,Bitmap b)throws IOException {
        File tmp=new File(photos,s.filename()+".tmp"), dest=new File(photos,s.filename());
        try {
            try(FileOutputStream out=new FileOutputStream(tmp)){if(!b.compress(Bitmap.CompressFormat.PNG,100,out))throw new IOException("PNG encoding failed");out.getFD().sync();}
            if(!tmp.renameTo(dest))throw new IOException("Не удалось сохранить PNG");
            ContentValues v=new ContentValues();v.put("uuid",s.uuid);v.put("lat",s.lat);v.put("lon",s.lon);v.put("accuracy",s.accuracy);if(s.compass==null)v.putNull("compass");else v.put("compass",s.compass);v.put("date",s.date);v.put("user",s.user);v.put("scope",s.scope);v.put("sent",0);
            try {getWritableDatabase().insertOrThrow("shots",null,v);}catch(RuntimeException e){dest.delete();throw e;}
        }finally{tmp.delete();}
        // The SQLite row and PNG are already durable; CSV is a derived index.
        try{rebuildCsv();}catch(IOException e){android.util.Log.w("InfraVision","CSV rebuild will retry",e);}
    }
    synchronized List<Shot> list(String scope, boolean pendingOnly){
        ArrayList<Shot> result=new ArrayList<>();String where=scope==null?null:"scope=?";String[] args=scope==null?null:new String[]{scope};
        if(pendingOnly)where=where==null?"sent=0":where+" AND sent=0";
        try(Cursor c=getReadableDatabase().query("shots",new String[]{"uuid","lat","lon","accuracy","compass","date","user","scope","sent"},where,args,null,null,"date DESC, uuid")){
            while(c.moveToNext())result.add(new Shot(c.getString(0),c.isNull(1)?null:c.getDouble(1),c.isNull(2)?null:c.getDouble(2),c.isNull(3)?null:c.getDouble(3),c.isNull(4)?null:c.getDouble(4),c.getString(5),c.getString(6),c.getString(7),c.getInt(8)!=0));
        }return result;
    }
    synchronized void markSent(String id){ContentValues v=new ContentValues();v.put("sent",1);getWritableDatabase().update("shots",v,"uuid=?",new String[]{id});}
    File file(Shot s){return new File(photos,s.filename());}
    static String csv(String value){return "\""+value.replace("\"","\"\"")+"\"";}
    static String csvText(List<Shot> rows){StringBuilder b=new StringBuilder(HEADER);for(Shot s:rows)b.append(s.uuid).append(',').append(s.lon==null?"":s.lon).append(',').append(s.lat==null?"":s.lat).append(',').append(s.compass==null?"":s.compass).append(',').append(csv(s.date)).append(',').append(csv(s.user)).append("\r\n");return b.toString();}
    synchronized void rebuildCsv()throws IOException{AtomicFile f=new AtomicFile(new File(root,"listing.csv"));FileOutputStream out=f.startWrite();try{out.write(csvText(list(null,false)).getBytes(StandardCharsets.UTF_8));f.finishWrite(out);}catch(Exception e){f.failWrite(out);throw new IOException(e);}}
    synchronized void export(OutputStream out,List<Shot> rows)throws IOException{
        try(ZipOutputStream zip=new ZipOutputStream(out,StandardCharsets.UTF_8)){
            zip.setLevel(1);zip.putNextEntry(new ZipEntry("photos/"));zip.closeEntry();
            zip.putNextEntry(new ZipEntry("listing.csv"));zip.write(csvText(rows).getBytes(StandardCharsets.UTF_8));zip.closeEntry();
            byte[] buffer=new byte[65536];for(Shot s:rows){zip.putNextEntry(new ZipEntry("photos/"+s.filename()));try(InputStream in=new FileInputStream(file(s))){int n;while((n=in.read(buffer))!=-1)zip.write(buffer,0,n);}zip.closeEntry();}
        }
    }
}
