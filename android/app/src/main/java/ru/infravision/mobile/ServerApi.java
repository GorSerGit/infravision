package ru.infravision.mobile;

import java.net.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.UUID;
import org.json.JSONObject;

final class ServerApi {
    static final class Session {
        final String auth, upload, key, header, user;
        Session(String auth,String upload,String key,String header,String user){this.auth=auth;this.upload=upload;this.key=key;this.header=header;this.user=user;}
        String scope(){return upload+"\n"+user;}
    }
    static void validateUrl(String raw,boolean allowHttp)throws Exception{
        URI uri=new URI(raw);if(uri.getHost()==null || uri.getUserInfo()!=null || uri.getFragment()!=null || !("https".equalsIgnoreCase(uri.getScheme())||(allowHttp&&"http".equalsIgnoreCase(uri.getScheme()))))throw new IOException("Укажите полный HTTPS URL (HTTP — только для тестовой сети)");
    }
    static HttpURLConnection open(String endpoint,Session s)throws IOException{
        HttpURLConnection c=(HttpURLConnection)new URL(endpoint).openConnection();c.setConnectTimeout(15000);c.setReadTimeout(45000);c.setInstanceFollowRedirects(false);c.setRequestProperty("Accept","application/json");c.setRequestProperty(s.header,s.header.equals("Authorization")?"Bearer "+s.key:s.key);return c;
    }
    static String body(HttpURLConnection c)throws IOException{try(InputStream in=c.getInputStream();ByteArrayOutputStream out=new ByteArrayOutputStream()){byte[] b=new byte[4096];int n;while((n=in.read(b))!=-1){if(out.size()+n>65536)throw new IOException("Слишком большой ответ API");out.write(b,0,n);}return out.toString("UTF-8");}}
    static Session authenticate(String auth,String upload,String key,String header)throws Exception{
        Session s=new Session(auth,upload,key,header,"");HttpURLConnection c=open(auth,s);try{c.setRequestMethod("GET");int status=c.getResponseCode();if(status<200||status>=300)throw new IOException("Авторизация: HTTP "+status);JSONObject j=new JSONObject(body(c));Object u=j.opt("user");if(u instanceof JSONObject)u=((JSONObject)u).opt("id");if(u==null||u==JSONObject.NULL)u=j.opt("user_id");if(u==null||u==JSONObject.NULL)u=j.opt("id");if(!(u instanceof String||u instanceof Number)||u.toString().trim().isEmpty())throw new IOException("API должен вернуть user, user_id или id");return new Session(auth,upload,key,header,u.toString());}finally{c.disconnect();}
    }
    static void text(OutputStream o,String s)throws IOException{o.write(s.getBytes(StandardCharsets.UTF_8));}
    static void field(OutputStream o,String b,String name,String value)throws IOException{text(o,"--"+b+"\r\nContent-Disposition: form-data; name=\""+name+"\"\r\n\r\n"+value+"\r\n");}
    static void upload(Session s,CaptureStore.Shot p,File file)throws IOException{
        if(!p.hasLocation())throw new IOException("Нет GPS-координат; снимок доступен только для ZIP");
        if(!file.isFile())throw new IOException("Локальный PNG отсутствует");
        String b="InfraVision"+UUID.randomUUID().toString().replace("-","");
        ByteArrayOutputStream prefix=new ByteArrayOutputStream();
        field(prefix,b,"long",Double.toString(p.lon));field(prefix,b,"lat",Double.toString(p.lat));field(prefix,b,"compass",p.compass==null?"":p.compass.toString());field(prefix,b,"date",p.date);field(prefix,b,"user",p.user);
        text(prefix,"--"+b+"\r\nContent-Disposition: form-data; name=\"file\"; filename=\""+p.filename()+"\"\r\nContent-Type: image/png\r\n\r\n");
        byte[] head=prefix.toByteArray(),tail=("\r\n--"+b+"--\r\n").getBytes(StandardCharsets.UTF_8);
        HttpURLConnection c=open(s.upload,s);
        try{c.setRequestMethod("POST");c.setDoOutput(true);c.setFixedLengthStreamingMode(head.length+file.length()+tail.length);c.setRequestProperty("Content-Type","multipart/form-data; boundary="+b);c.setRequestProperty("Idempotency-Key",p.uuid);
            try(OutputStream o=c.getOutputStream()){
                o.write(head);try(InputStream in=new FileInputStream(file)){byte[] buf=new byte[65536];int n;while((n=in.read(buf))!=-1)o.write(buf,0,n);}o.write(tail);
            }
            int code=c.getResponseCode();if(code<200||code>=300)throw new IOException("HTTP "+code);
        }finally{c.disconnect();}
    }
}
