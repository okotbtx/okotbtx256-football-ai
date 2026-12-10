const CACHE_NAME="okot-football-ai-v18";
const APP_FILES=["./","./index.html","./login.html","./manifest.webmanifest","./icon.svg"];
self.addEventListener("install",event=>{
 event.waitUntil(caches.open(CACHE_NAME).then(cache=>cache.addAll(APP_FILES)));
 self.skipWaiting();
});
self.addEventListener("activate",event=>{
 event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(key=>key!==CACHE_NAME).map(key=>caches.delete(key)))));
 self.clients.claim();
});
self.addEventListener("fetch",event=>{
 const url=new URL(event.request.url);
 if(event.request.method!=="GET"||url.origin!==self.location.origin)return;
 if(url.pathname.endsWith("/data/predictions.json")||url.pathname.endsWith("/data/fixtures.csv")){
  event.respondWith((async()=>{
   const cache=await caches.open(CACHE_NAME);
   try{
    const fresh=await fetch(event.request,{cache:"no-store"});
    if(fresh.ok)await cache.put(event.request,fresh.clone());
    return fresh;
   }catch(error){
    const cached=await cache.match(event.request);
    if(cached)return cached;
    throw error;
   }
  })());
  return;
 }
 if(event.request.mode==="navigate"||APP_FILES.some(file=>url.pathname.endsWith(file.replace("./","/")))){
  event.respondWith((async()=>{
   const cache=await caches.open(CACHE_NAME);
   try{
    const fresh=await fetch(event.request,{cache:"no-cache"});
    if(fresh.ok)await cache.put(event.request,fresh.clone());
    return fresh;
   }catch(error){
    const cached=await cache.match(event.request);
    if(cached)return cached;
    throw error;
   }
  })());
 }
});
