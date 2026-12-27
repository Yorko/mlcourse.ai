// Local files cannot send YouTube an HTTP Referer (player error 153).
// Keep the direct watch links and leave HTTP(S) players and Plotly frames alone.
if (window.location.protocol === "file:") {
  document.addEventListener("DOMContentLoaded", () => {
    const players = document.querySelectorAll('.youtube-player');
    if (!players.length) return;

    const note = document.createElement("p");
    note.textContent = "For embedded playback, run make serve in the course repository and open http://127.0.0.1:8000/. Otherwise, use the YouTube links on this page.";
    players[0].before(note);
    players.forEach(player => player.remove());
  });
}
