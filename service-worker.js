const CACHE_NAME="okot-football-ai-v16";
const APP_FILES=["./","./index.html","./login.html","./manifest.webmanifest","./icon.svg"];
self.addEventListener("install",event=>{event.waitUntil(caches.open(CACHE_NAME).then(cache=>cache.addAll(APP_FILES)));self.skipWaiting()});
self.addEventListener("activate",event=>{event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(key=>key!==CACHE_NAME).map(key=>caches.delete(key)))));self.clients.claim()});
self.addEventListener("fetch",event=>{
 const url=new URL(event.request.url);
 if(event.request.method!=="GET"||url.origin!==self.location.origin)return;
 if(url.pathname.endsWith("/data/predictions.json")){
  event.respondWith((async()=>{
   const cache=await caches.open(CACHE_NAME);
   const cached=await cache.match(event.request);
   const refresh=fetch(event.request).then(response=>{
    if(response.ok)cache.put(event.request,response.clone());
    return response;
   });
   if(cached){event.waitUntil(refresh.catch(()=>{}));return cached;}
   return refresh;
  })());
  return;
 }
 if(event.request.mode==="navigate"||APP_FILES.some(file=>url.pathname.endsWith(file.replace("./","/")))){
  event.respondWith(caches.match(event.request).then(cached=>cached||fetch(event.request)));
 }
});
