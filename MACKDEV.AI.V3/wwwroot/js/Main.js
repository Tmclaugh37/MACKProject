
var intServerTime = Date.now();
var loopTime = intServerTime;

function loopMain() {
    var timeNow = Date.now
    var elapsed = timeNow - loopTime;

    if (elapsed > (1000 / 30)) {
        loopTime = timeNow; 
        loop();
    } 
    window.requestAnimationFrame(loopMain);
}
function loop() {
    console.log('loop')
}







function InitMain() {
    InitVoice();
    window.requestAnimationFrame(loopMain);
}
var isClickedonenabled = 0;



document.addEventListener('DOMContentLoaded',  ()=> {
    InitVoice();
});

















