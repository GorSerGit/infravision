package ru.infravision.mobile;
import android.content.Context;
import android.content.SharedPreferences;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;
import javax.crypto.*;
import javax.crypto.spec.GCMParameterSpec;
import java.security.KeyStore;
import java.nio.charset.StandardCharsets;

final class KeyVault {
    static final String ALIAS="infravision_employee_key";
    final SharedPreferences p;
    KeyVault(Context c){p=c.getSharedPreferences("session",Context.MODE_PRIVATE);}
    SecretKey key()throws Exception{KeyStore ks=KeyStore.getInstance("AndroidKeyStore");ks.load(null);if(ks.containsAlias(ALIAS))return (SecretKey)ks.getKey(ALIAS,null);KeyGenerator g=KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES,"AndroidKeyStore");g.init(new KeyGenParameterSpec.Builder(ALIAS,KeyProperties.PURPOSE_ENCRYPT|KeyProperties.PURPOSE_DECRYPT).setBlockModes(KeyProperties.BLOCK_MODE_GCM).setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).build());return g.generateKey();}
    void save(ServerApi.Session s)throws Exception{Cipher c=Cipher.getInstance("AES/GCM/NoPadding");c.init(Cipher.ENCRYPT_MODE,key());String encrypted=Base64.encodeToString(c.doFinal(s.key.getBytes(StandardCharsets.UTF_8)),Base64.NO_WRAP);if(!p.edit().putString("auth",s.auth).putString("upload",s.upload).putString("header",s.header).putString("user",s.user).putString("key",encrypted).putString("iv",Base64.encodeToString(c.getIV(),Base64.NO_WRAP)).commit())throw new java.io.IOException("Не удалось сохранить сессию");}
    ServerApi.Session load(){try{if(!p.contains("key"))return null;Cipher c=Cipher.getInstance("AES/GCM/NoPadding");c.init(Cipher.DECRYPT_MODE,key(),new GCMParameterSpec(128,Base64.decode(p.getString("iv",""),Base64.NO_WRAP)));String k=new String(c.doFinal(Base64.decode(p.getString("key",""),Base64.NO_WRAP)),StandardCharsets.UTF_8);return new ServerApi.Session(p.getString("auth",""),p.getString("upload",""),k,p.getString("header","X-API-Key"),p.getString("user",""));}catch(Exception e){return null;}}
    void clear(){p.edit().clear().commit();}
}
