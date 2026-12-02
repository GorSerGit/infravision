package ru.infravision.mobile;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.hardware.*;
import android.hardware.camera2.*;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.location.*;
import android.media.*;
import android.net.Uri;
import android.os.*;
import android.text.InputType;
import android.util.Size;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.*;

public final class MainActivity extends Activity implements SensorEventListener, LocationListener {
    final int BLUE=0xff1447ef, NAVY=0xff102243, MUTED=0xff60718c, BG=0xfff1f5fc, WHITE=0xffffffff;
    static final int PERMISSIONS=21, ZIP_REQUEST=22;
    final ExecutorService worker=Executors.newSingleThreadExecutor();
    final Handler ui=new Handler(Looper.getMainLooper());
    private static final String DEMO_AUTH = "http://193.233.247.245:8080/api/auth/me";
    private static final String DEMO_UPLOAD = "http://193.233.247.245:8080/api/photos";
    private static final String DEMO_KEY = "local-test-key"; // Public demo credential only, never a production key.
    CaptureStore store; KeyVault vault; ServerApi.Session session;
    LocationManager locations; SensorManager sensors; Location fix; float[] rotation; long rotationTime; float[] gravity, magnetic;
    LinearLayout root; TextView gpsText, compassText, queueText, message, previewInfo; Button shoot, send, export, cameraButton, logout; TextureView texture;
    CameraDevice camera; Surface previewSurface; CameraCaptureSession cameraSession; ImageReader reader; CaptureRequest.Builder preview; Size previewSize; int orientation; boolean cameraOpen=false, busy=false, capturing=false, resumed=false; int cameraGeneration=0;
    boolean openAfterPermission=false;
    CaptureStore.Shot pendingShot; List<CaptureStore.Shot> zipRows;
    final Runnable ticker=new Runnable(){public void run(){if(resumed){updateSensors();ui.postDelayed(this,750);}}};

    @Override public void onCreate(Bundle b){super.onCreate(b);store=new CaptureStore(this);vault=new KeyVault(this);session=vault.load();locations=(LocationManager)getSystemService(LOCATION_SERVICE);sensors=(SensorManager)getSystemService(SENSOR_SERVICE);if(b!=null&&b.getBoolean("export_pending")&&session!=null)zipRows=store.list(session.scope(),true);try{store.rebuildCsv();}catch(IOException ignored){}if(session==null){if(getPreferences(MODE_PRIVATE).getBoolean("manual_login",false))loginScreen();else demoLogin();}else home();}
    @Override protected void onSaveInstanceState(Bundle b){b.putBoolean("export_pending",zipRows!=null);super.onSaveInstanceState(b);}
    @Override protected void onResume(){super.onResume();resumed=true;startSensors();ui.removeCallbacks(ticker);ui.post(ticker);if(openAfterPermission&&granted(Manifest.permission.CAMERA)){openAfterPermission=false;cameraScreen();}}
    @Override protected void onPause(){resumed=false;ui.removeCallbacks(ticker);if(locations!=null)locations.removeUpdates(this);if(sensors!=null)sensors.unregisterListener(this);if(cameraOpen){closeCamera();if(session!=null)home();}super.onPause();}
    @Override protected void onDestroy(){closeCamera();worker.shutdown();super.onDestroy();}
    int dp(float n){return Math.round(n*getResources().getDisplayMetrics().density);}
    GradientDrawable rounded(int color,int radius){GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));return d;}
    TextView text(String value,int size,int color){TextView t=new TextView(this);t.setText(value);t.setTextSize(size);t.setTextColor(color);return t;}
    TextView title(String value,int size){TextView t=text(value,size,NAVY);t.setTypeface(Typeface.DEFAULT,Typeface.BOLD);return t;}
    void gap(LinearLayout l,int px){Space s=new Space(this);l.addView(s,new LinearLayout.LayoutParams(1,dp(px)));}
    void add(LinearLayout l,View v){l.addView(v,new LinearLayout.LayoutParams(-1,-2));}
    Button button(String label,boolean primary,Runnable action){Button b=new Button(this);b.setAllCaps(false);b.setText(label);b.setTextSize(15);b.setTextColor(primary?WHITE:BLUE);b.setBackground(rounded(primary?BLUE:0xffe3ebff,12));b.setMinHeight(dp(49));b.setPadding(dp(10),dp(8),dp(10),dp(8));b.setOnClickListener(v->action.run());return b;}
    LinearLayout card(){LinearLayout l=new LinearLayout(this);l.setOrientation(1);l.setPadding(dp(16),dp(14),dp(16),dp(14));l.setBackground(rounded(WHITE,16));return l;}
    void base(String subtitle){ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.setBackgroundColor(BG);root=new LinearLayout(this);root.setOrientation(1);root.setPadding(dp(20),dp(18),dp(20),dp(24));scroll.addView(root,new ScrollView.LayoutParams(-1,-2));setContentView(scroll);scroll.setOnApplyWindowInsetsListener((v,insets)->{v.setPadding(insets.getSystemWindowInsetLeft(),insets.getSystemWindowInsetTop(),insets.getSystemWindowInsetRight(),insets.getSystemWindowInsetBottom());return insets.consumeSystemWindowInsets();});scroll.requestApplyInsets();add(root,title("InfraVision Field",28));add(root,text(subtitle,14,MUTED));gap(root,18);}
    EditText input(LinearLayout l,String label,String hint,String value,boolean secret){add(l,text(label,13,MUTED));EditText e=new EditText(this);e.setSingleLine(true);e.setTextSize(14);e.setInputType(secret?InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_PASSWORD:InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_URI);e.setHint(hint);e.setText(value);add(l,e);gap(l,8);return e;}
    void demoLogin(){
        cameraOpen=false; gpsText=compassText=queueText=null;
        base("Полевой сбор данных");
        LinearLayout c=card();add(root,c);
        add(c,title("Подключение к тестовому серверу",20));
        gap(c,12);
        add(c,new ProgressBar(this));
        add(c,text("Автоматический вход сотрудника…",14,MUTED));
        worker.execute(()->{
            try{
                ServerApi.Session s=ServerApi.authenticate(DEMO_AUTH,DEMO_UPLOAD,DEMO_KEY,"X-API-Key");
                vault.save(s);
                ui.post(()->{if(isFinishing()||isDestroyed())return;session=s;home();if(resumed)requestPermissionsIfNeeded();});
            }catch(Exception e){
                ui.post(()->{if(isFinishing()||isDestroyed())return;loginScreen();message.setText("Автовход не выполнен: "+safe(e)+". Проверьте сервер или повторите вход.");});
            }
        });
    }
    void loginScreen(){cameraOpen=false;gpsText=compassText=queueText=null;base("Мобильное обследование инфраструктуры");LinearLayout c=card();add(root,c);add(c,title("Вход сотрудника",20));gap(c,12);EditText auth=input(c,"URL авторизации (GET)",DEMO_AUTH,DEMO_AUTH,false);EditText upload=input(c,"URL загрузки (POST)",DEMO_UPLOAD,DEMO_UPLOAD,false);EditText key=input(c,"API-ключ сотрудника","Введите ключ",DEMO_KEY,true);CheckBox bearer=new CheckBox(this);bearer.setText("Authorization: Bearer (иначе X-API-Key)");add(c,bearer);CheckBox http=new CheckBox(this);http.setText("Разрешить HTTP для тестового сервера");http.setChecked(true);add(c,http);message=text("Первый вход требует подключения к серверу.",13,MUTED);add(c,message);gap(c,12);final Button[] btn=new Button[1];btn[0]=button("Войти",true,()->{String a=auth.getText().toString().trim(),u=upload.getText().toString().trim(),k=key.getText().toString().trim(),h=bearer.isChecked()?"Authorization":"X-API-Key";try{ServerApi.validateUrl(a,http.isChecked());ServerApi.validateUrl(u,http.isChecked());if(k.isEmpty())throw new IOException("Введите API-ключ");}catch(Exception ex){message.setText(ex.getMessage());return;}btn[0].setEnabled(false);message.setText("Проверка ключа…");worker.execute(()->{try{ServerApi.Session s=ServerApi.authenticate(a,u,k,h);vault.save(s);ui.post(()->{if(isFinishing()||isDestroyed())return;session=s;home();requestPermissionsIfNeeded();});}catch(Exception e){ui.post(()->{btn[0].setEnabled(true);message.setText("Ошибка: "+safe(e));});}});});add(c,btn[0]);gap(root,14);add(root,text("После успешного входа съёмка работает без интернета. Файлы остаются на устройстве до отправки или экспорта.",14,MUTED));}
    void home(){cameraOpen=false;previewInfo=null;shoot=null;base("Полевой сбор данных");LinearLayout account=card();add(root,account);add(account,text("СОТРУДНИК",12,MUTED));add(account,title(session.user,20));gap(account,4);add(account,text("Сохранённая авторизация • доступ офлайн",13,MUTED));gap(root,12);LinearLayout status=card();add(root,status);add(status,title("Геопривязка",19));gap(status,7);gpsText=text("Ожидание GPS…",15,NAVY);add(status,gpsText);compassText=text("Ожидание компаса…",14,MUTED);add(status,compassText);gap(status,8);add(status,button("Разрешения и GPS",false,this::requestPermissionsIfNeeded));gap(root,12);LinearLayout q=card();add(root,q);add(q,title("Очередь обследований",19));queueText=text("",15,NAVY);add(q,queueText);gap(q,12);cameraButton=button("Сделать фотографию",true,this::cameraScreen);add(q,cameraButton);gap(q,9);send=button("Отправить на сервер",false,this::sendQueue);add(q,send);gap(q,9);export=button("Сохранить ZIP на телефон",false,this::chooseZip);add(q,export);gap(q,8);message=text("",13,MUTED);add(q,message);gap(root,12);LinearLayout latest=card();add(root,latest);add(latest,title("Последние фотографии",18));List<CaptureStore.Shot> rows=store.list(session.scope(),false);if(rows.isEmpty())add(latest,text("Снимков пока нет.",14,MUTED));for(int i=0;i<Math.min(5,rows.size());i++){CaptureStore.Shot s=rows.get(i);gap(latest,8);LinearLayout row=new LinearLayout(this);row.setOrientation(0);ImageView thumb=new ImageView(this);BitmapFactory.Options opts=new BitmapFactory.Options();opts.inSampleSize=8;thumb.setImageBitmap(BitmapFactory.decodeFile(store.file(s).getAbsolutePath(),opts));thumb.setScaleType(ImageView.ScaleType.CENTER_CROP);row.addView(thumb,new LinearLayout.LayoutParams(dp(65),dp(58)));LinearLayout desc=new LinearLayout(this);desc.setOrientation(1);desc.setPadding(dp(10),0,0,0);desc.addView(text(s.sent?"Отправлено":"Ожидает отправки",14,s.sent?0xff13854d:0xffa06b08));desc.addView(text(s.date+"\n"+(s.hasLocation()?String.format(Locale.US,"%.5f, %.5f",s.lat,s.lon):"Без GPS • только ZIP"),11,MUTED));row.addView(desc,new LinearLayout.LayoutParams(0,-2,1));add(latest,row);}gap(root,12);logout=button("Выйти / сменить сервер",false,()->new AlertDialog.Builder(this).setTitle("Выйти?").setMessage("Локальные фотографии сохранятся. Для доступа к очереди снова войдите тем же сотрудником на тот же сервер.").setNegativeButton("Отмена",null).setPositiveButton("Выйти",(d,w)->{getPreferences(MODE_PRIVATE).edit().putBoolean("manual_login",true).apply();vault.clear();session=null;loginScreen();}).show());add(root,logout);updateQueue();updateSensors();}
    void updateQueue(){
        if(session==null||queueText==null)return;
        List<CaptureStore.Shot> pending=store.list(session.scope(),true);
        int all=store.list(session.scope(),false).size(),p=pending.size(),missing=0;
        for(CaptureStore.Shot s:pending)if(!s.hasLocation())missing++;
        queueText.setText("Ожидают: "+p+"   •   Отправлено: "+(all-p)+(missing>0?"\nБез GPS (только ZIP): "+missing:""));
        if(send!=null)send.setEnabled(!busy&&p>missing);
        if(export!=null)export.setEnabled(!busy&&p>0);
        if(cameraButton!=null)cameraButton.setEnabled(!busy);
        if(logout!=null)logout.setEnabled(!busy);
    }
    boolean granted(String p){return checkSelfPermission(p)==PackageManager.PERMISSION_GRANTED;}
    void requestPermissionsIfNeeded(){ArrayList<String> p=new ArrayList<>();if(!granted(Manifest.permission.CAMERA))p.add(Manifest.permission.CAMERA);if(!granted(Manifest.permission.ACCESS_FINE_LOCATION)){p.add(Manifest.permission.ACCESS_FINE_LOCATION);p.add(Manifest.permission.ACCESS_COARSE_LOCATION);}if(!p.isEmpty())requestPermissions(p.toArray(new String[0]),PERMISSIONS);else{startSensors();if(!locations.isProviderEnabled(LocationManager.GPS_PROVIDER))startActivity(new Intent(android.provider.Settings.ACTION_LOCATION_SOURCE_SETTINGS));}}
    @Override public void onRequestPermissionsResult(int r,String[] p,int[] g){super.onRequestPermissionsResult(r,p,g);startSensors();updateSensors();if(r==PERMISSIONS&&openAfterPermission){if(!granted(Manifest.permission.CAMERA)){openAfterPermission=false;toast("Разрешите доступ к камере в настройках приложения.");}else if(resumed){openAfterPermission=false;cameraScreen();}}}
    void startSensors(){
        if(sensors!=null){sensors.unregisterListener(this);Sensor rot=sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);if(rot!=null)sensors.registerListener(this,rot,SensorManager.SENSOR_DELAY_UI);else{Sensor a=sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER),v=sensors.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD);if(a!=null&&v!=null){sensors.registerListener(this,a,SensorManager.SENSOR_DELAY_UI);sensors.registerListener(this,v,SensorManager.SENSOR_DELAY_UI);}}}
        if(locations==null)return;
        boolean fine=checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)==PackageManager.PERMISSION_GRANTED;
        boolean coarse=checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION)==PackageManager.PERMISSION_GRANTED;
        try{locations.removeUpdates(this);}catch(SecurityException ignored){}
        if(!fine&&!coarse){fix=null;return;}
        for(String provider:new String[]{LocationManager.GPS_PROVIDER,LocationManager.NETWORK_PROVIDER}){
            if(LocationManager.GPS_PROVIDER.equals(provider)&&!fine)continue;
            try{if(!locations.isProviderEnabled(provider))continue;
                locations.requestLocationUpdates(provider,1000,0,this,Looper.getMainLooper());
                acceptFix(locations.getLastKnownLocation(provider));
            }catch(SecurityException|IllegalArgumentException ignored){}
        }
    }
    boolean fresh(Location l){if(l==null||!l.hasAccuracy()||!Float.isFinite(l.getAccuracy())||l.getAccuracy()<0)return false;long age=SystemClock.elapsedRealtimeNanos()-l.getElapsedRealtimeNanos();return age>=0&&age<=120_000_000_000L&&Double.isFinite(l.getLatitude())&&Double.isFinite(l.getLongitude())&&Math.abs(l.getLatitude())<=90&&Math.abs(l.getLongitude())<=180;}
    boolean locationAllowed(){return granted(Manifest.permission.ACCESS_FINE_LOCATION)||granted(Manifest.permission.ACCESS_COARSE_LOCATION);}
    Location usableFix(){if(!locationAllowed()||locations==null||!fresh(fix))return null;try{if(!locations.isProviderEnabled(fix.getProvider()))return null;}catch(Exception e){return null;}return new Location(fix);}
    void acceptFix(Location l){if(!fresh(l))return;if(usableFix()==null||l.getAccuracy()<=fix.getAccuracy()||l.getElapsedRealtimeNanos()-fix.getElapsedRealtimeNanos()>15_000_000_000L)fix=new Location(l);}
    @Override public void onLocationChanged(Location l){acceptFix(l);updateSensors();}
    @Override public void onProviderEnabled(String p){startSensors();updateSensors();}
    @Override public void onProviderDisabled(String p){if(fix!=null&&p.equals(fix.getProvider()))fix=null;startSensors();updateSensors();}
    @Override public void onStatusChanged(String p,int s,Bundle b){}
    @Override public void onAccuracyChanged(Sensor s,int accuracy){if((s.getType()==Sensor.TYPE_MAGNETIC_FIELD||s.getType()==Sensor.TYPE_ROTATION_VECTOR)&&accuracy==SensorManager.SENSOR_STATUS_UNRELIABLE){rotation=null;rotationTime=0;}}
    @Override public void onSensorChanged(SensorEvent e){if(e.accuracy==SensorManager.SENSOR_STATUS_UNRELIABLE&&(e.sensor.getType()==Sensor.TYPE_ROTATION_VECTOR||e.sensor.getType()==Sensor.TYPE_MAGNETIC_FIELD))return;float[] r=new float[9];if(e.sensor.getType()==Sensor.TYPE_ROTATION_VECTOR){SensorManager.getRotationMatrixFromVector(r,e.values);rotation=r;rotationTime=e.timestamp;}else{if(e.sensor.getType()==Sensor.TYPE_ACCELEROMETER)gravity=e.values.clone();if(e.sensor.getType()==Sensor.TYPE_MAGNETIC_FIELD)magnetic=e.values.clone();if(gravity!=null&&magnetic!=null&&SensorManager.getRotationMatrix(r,null,gravity,magnetic)){rotation=r;rotationTime=e.timestamp;}}}
    boolean goodFix(){Location l=usableFix();return l!=null&&l.getAccuracy()<=50;}
    Double heading(){if(rotation==null||SystemClock.elapsedRealtimeNanos()-rotationTime>5_000_000_000L||usableFix()==null)return null;double east=-rotation[2],north=-rotation[5];if(Math.hypot(east,north)<0.15)return null;double deg=Math.toDegrees(Math.atan2(east,north));GeomagneticField field=new GeomagneticField((float)fix.getLatitude(),(float)fix.getLongitude(),(float)(fix.hasAltitude()?fix.getAltitude():0),System.currentTimeMillis());return Math.round(((deg+field.getDeclination()+360)%360)*10)%3600/10.0;}
    void updateSensors(){
        Location l=usableFix();
        String g=l==null?"GPS: позиция пока недоступна":String.format(Locale.US,"GPS: %.6f, %.6f • ±%.0f м%s",l.getLatitude(),l.getLongitude(),l.getAccuracy(),l.getAccuracy()>50?" (низкая точность)":"");
        Double h=heading();
        String c=h==null?"Азимут: недоступен / камера направлена вертикально":String.format(Locale.US,"Азимут камеры: %.1f° (истинный север)",h);
        if(gpsText!=null){gpsText.setText(g);gpsText.setTextColor(goodFix()?0xff13854d:NAVY);}
        if(compassText!=null)compassText.setText(c);
        if(previewInfo!=null)previewInfo.setText(g+"\n"+c+(cameraSession==null?"\nЗапуск камеры…":l==null?"\nСнимок можно сохранить без GPS, только локально.":""));
        if(shoot!=null)shoot.setEnabled(!capturing&&cameraSession!=null);
    }
    void cameraScreen(){if(!granted(Manifest.permission.CAMERA)){openAfterPermission=true;requestPermissionsIfNeeded();return;}if(cameraOpen||busy)return;startSensors();base("Наведите камеру на объект");gpsText=compassText=null;cameraOpen=true;int gen=++cameraGeneration;texture=new TextureView(this);root.addView(texture,new LinearLayout.LayoutParams(-1,dp(370)));gap(root,10);previewInfo=text("",13,NAVY);add(root,previewInfo);gap(root,10);shoot=button("Сохранить снимок",true,this::shutter);shoot.setEnabled(false);add(root,shoot);gap(root,8);add(root,button("Назад",false,()->{if(capturing)return;closeCamera();home();}));texture.setSurfaceTextureListener(new TextureView.SurfaceTextureListener(){public void onSurfaceTextureAvailable(SurfaceTexture t,int w,int h){openCamera(gen);}public void onSurfaceTextureSizeChanged(SurfaceTexture t,int w,int h){configurePreview();}public boolean onSurfaceTextureDestroyed(SurfaceTexture t){return true;}public void onSurfaceTextureUpdated(SurfaceTexture t){}});if(texture.isAvailable())openCamera(gen);updateSensors();}
    void configurePreview(){if(texture==null||previewSize==null)return;int w=texture.getWidth(),h=texture.getHeight();if(w<=0||h<=0)return;float ratio=orientation%180==0?(float)previewSize.getWidth()/previewSize.getHeight():(float)previewSize.getHeight()/previewSize.getWidth();float viewRatio=(float)w/h;Matrix m=new Matrix();if(ratio>viewRatio)m.setScale(ratio/viewRatio,1f,w/2f,h/2f);else m.setScale(1f,viewRatio/ratio,w/2f,h/2f);texture.setTransform(m);}
    void openCamera(int gen){try{CameraManager manager=(CameraManager)getSystemService(CAMERA_SERVICE);String rear=null;CameraCharacteristics ch=null;for(String id:manager.getCameraIdList()){CameraCharacteristics c=manager.getCameraCharacteristics(id);if(Integer.valueOf(CameraCharacteristics.LENS_FACING_BACK).equals(c.get(CameraCharacteristics.LENS_FACING))){rear=id;ch=c;break;}}if(rear==null)throw new IOException("Задняя камера не найдена");orientation=ch.get(CameraCharacteristics.SENSOR_ORIENTATION);StreamConfigurationMap map=ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);if(map==null)throw new IOException("Камера не предоставляет форматы");Size jpeg=chooseSize(map.getOutputSizes(ImageFormat.JPEG),2560);previewSize=chooseSize(map.getOutputSizes(SurfaceTexture.class),1280);reader=ImageReader.newInstance(jpeg.getWidth(),jpeg.getHeight(),ImageFormat.JPEG,2);reader.setOnImageAvailableListener(r->onImage(r,gen),ui);configurePreview();manager.openCamera(rear,new CameraDevice.StateCallback(){public void onOpened(CameraDevice c){if(!cameraOpen||gen!=cameraGeneration){c.close();return;}camera=c;startPreview(gen);}public void onDisconnected(CameraDevice c){c.close();if(gen==cameraGeneration)cameraError("Камера отключена");}public void onError(CameraDevice c,int e){c.close();if(gen==cameraGeneration)cameraError("Ошибка камеры: "+e);}},ui);}catch(Exception e){cameraError(safe(e));}}
    Size chooseSize(Size[] sizes,int limit)throws IOException{if(sizes==null||sizes.length==0)throw new IOException("Нет поддерживаемого разрешения");Size best=null,smallest=sizes[0];for(Size s:sizes){if((long)s.getWidth()*s.getHeight()<(long)smallest.getWidth()*smallest.getHeight())smallest=s;if(Math.max(s.getWidth(),s.getHeight())<=limit&&(best==null||(long)s.getWidth()*s.getHeight()>(long)best.getWidth()*best.getHeight()))best=s;}return best==null?smallest:best;}
    void startPreview(int gen){try{SurfaceTexture st=texture.getSurfaceTexture();st.setDefaultBufferSize(previewSize.getWidth(),previewSize.getHeight());Surface surface=new Surface(st);previewSurface=surface;preview=camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);preview.addTarget(surface);preview.set(CaptureRequest.CONTROL_AF_MODE,CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);camera.createCaptureSession(Arrays.asList(surface,reader.getSurface()),new CameraCaptureSession.StateCallback(){public void onConfigured(CameraCaptureSession s){if(gen!=cameraGeneration||camera==null){s.close();return;}cameraSession=s;try{s.setRepeatingRequest(preview.build(),null,ui);updateSensors();}catch(Exception e){cameraError(safe(e));}}public void onConfigureFailed(CameraCaptureSession s){if(gen==cameraGeneration)cameraError("Не удалось запустить предпросмотр");}},ui);}catch(Exception e){cameraError(safe(e));}}
    void shutter(){
        if(capturing||cameraSession==null){toast("Камера ещё не готова");return;}
        Location l=usableFix();Double h=heading();
        if(l==null){new AlertDialog.Builder(this).setTitle("Нет GPS-координат").setMessage("Сохранить снимок без координат? Он останется на телефоне и будет доступен в ZIP, но не отправится через API.").setNegativeButton("Отмена",null).setPositiveButton("Сохранить локально",(d,w)->capture()).show();}
        else if(l.getAccuracy()>50||h==null){String note=(l.getAccuracy()>50?"Низкая точность GPS: ±"+Math.round(l.getAccuracy())+" м. ":"")+(h==null?"Азимут недоступен. ":"");new AlertDialog.Builder(this).setTitle("Проверьте геопривязку").setMessage(note+"Сохранить снимок?").setNegativeButton("Отмена",null).setPositiveButton("Сохранить",(d,w)->capture()).show();}
        else capture();
    }
    void capture(){if(capturing||cameraSession==null)return;try{capturing=true;Location l=usableFix();pendingShot=new CaptureStore.Shot(UUID.randomUUID().toString(),l==null?null:l.getLatitude(),l==null?null:l.getLongitude(),l==null?null:(double)l.getAccuracy(),l==null?null:heading(),Instant.now().toString(),session.user,session.scope(),false);CaptureRequest.Builder req=camera.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);req.addTarget(reader.getSurface());req.set(CaptureRequest.CONTROL_AF_MODE,CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);req.set(CaptureRequest.JPEG_ORIENTATION,orientation);cameraSession.capture(req.build(),new CameraCaptureSession.CaptureCallback(){@Override public void onCaptureFailed(CameraCaptureSession s,CaptureRequest r,CaptureFailure f){capturing=false;pendingShot=null;updateSensors();toast("Не удалось снять фотографию");}},ui);updateSensors();}catch(Exception e){capturing=false;pendingShot=null;updateSensors();toast(safe(e));}}
    void onImage(ImageReader r,int gen){try(Image im=r.acquireNextImage()){if(im==null||gen!=cameraGeneration||pendingShot==null)return;java.nio.ByteBuffer buf=im.getPlanes()[0].getBuffer();byte[] bytes=new byte[buf.remaining()];buf.get(bytes);CaptureStore.Shot shot=pendingShot;pendingShot=null;worker.execute(()->{Bitmap b=null;try{b=BitmapFactory.decodeByteArray(bytes,0,bytes.length);if(b==null)throw new IOException("Ошибка декодирования снимка");ExifInterface exif=new ExifInterface(new ByteArrayInputStream(bytes));int o=exif.getAttributeInt(ExifInterface.TAG_ORIENTATION,ExifInterface.ORIENTATION_NORMAL),angle=o==ExifInterface.ORIENTATION_ROTATE_90?90:o==ExifInterface.ORIENTATION_ROTATE_180?180:o==ExifInterface.ORIENTATION_ROTATE_270?270:0;if(angle!=0){Matrix m=new Matrix();m.postRotate(angle);Bitmap rotated=Bitmap.createBitmap(b,0,0,b.getWidth(),b.getHeight(),m,true);if(rotated!=b)b.recycle();b=rotated;}store.save(shot,b);ui.post(()->{if(isDestroyed())return;capturing=false;if(gen==cameraGeneration){closeCamera();home();message.setText("Снимок сохранён локально.");}else if(session!=null&&!cameraOpen){home();message.setText("Снимок сохранён локально.");}});}catch(Exception e){ui.post(()->{capturing=false;updateSensors();toast("Ошибка сохранения: "+safe(e));});}finally{if(b!=null)b.recycle();}});}catch(Exception e){capturing=false;pendingShot=null;updateSensors();toast(safe(e));}}
    void closeCamera(){cameraOpen=false;cameraGeneration++;pendingShot=null;if(cameraSession!=null){cameraSession.close();cameraSession=null;}if(camera!=null){camera.close();camera=null;}if(reader!=null){reader.close();reader=null;}if(previewSurface!=null){previewSurface.release();previewSurface=null;}capturing=false;}
    void cameraError(String s){closeCamera();if(session!=null){home();message.setText(s);}else toast(s);}
    void sendQueue(){if(busy||session==null)return;ServerApi.Session s=session;List<CaptureStore.Shot> rows=store.list(s.scope(),true);rows.removeIf(p->!p.hasLocation());if(rows.isEmpty()){toast("Нет снимков с GPS для отправки");return;}busy=true;updateQueue();message.setText("Отправка "+rows.size()+" снимков…");worker.execute(()->{int sent=0;String error=null;for(CaptureStore.Shot p:rows){try{ServerApi.upload(s,p,store.file(p));store.markSent(p.uuid);sent++;}catch(Exception e){error=safe(e);break;}}int n=sent;String err=error;ui.post(()->{if(isDestroyed())return;busy=false;home();message.setText("Отправлено: "+n+" из "+rows.size()+(err==null?"":". Остальные сохранены. Ошибка: "+err));});});}
    void chooseZip(){if(busy||session==null)return;zipRows=store.list(session.scope(),true);if(zipRows.isEmpty()){zipRows=null;return;}Intent i=new Intent(Intent.ACTION_CREATE_DOCUMENT);i.addCategory(Intent.CATEGORY_OPENABLE);i.setType("application/zip");i.putExtra(Intent.EXTRA_TITLE,"infravision_"+System.currentTimeMillis()+".zip");try{startActivityForResult(i,ZIP_REQUEST);}catch(Exception e){zipRows=null;toast(safe(e));}}
    @Override protected void onActivityResult(int r,int result,Intent data){super.onActivityResult(r,result,data);if(r!=ZIP_REQUEST)return;List<CaptureStore.Shot> rows=zipRows;zipRows=null;if(result!=RESULT_OK||data==null||data.getData()==null||rows==null)return;Uri uri=data.getData();busy=true;updateQueue();message.setText("Создание ZIP…");worker.execute(()->{try(OutputStream out=getContentResolver().openOutputStream(uri,"w")){if(out==null)throw new IOException("Не удалось открыть файл");store.export(out,rows);ui.post(()->{if(isDestroyed())return;busy=false;updateQueue();message.setText("ZIP сохранён: "+rows.size()+" фотографий. Очередь не изменена.");});}catch(Exception e){ui.post(()->{if(isDestroyed())return;busy=false;updateQueue();message.setText("Ошибка ZIP: "+safe(e));});}});}
    String safe(Exception e){return e.getMessage()==null?e.getClass().getSimpleName():e.getMessage();}
    void toast(String s){if(!isDestroyed())Toast.makeText(this,s,Toast.LENGTH_LONG).show();}
}
