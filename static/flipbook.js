document.addEventListener('DOMContentLoaded', () => {
  const container = document.querySelector('.open-book');
  if (container) {
    container.classList.add('ready');
  }

  const button = document.querySelector('.audio-toggle');
  if (!button) return;

  const audioId = button.dataset.audioTarget;
  const audio = document.getElementById(audioId);
  if (!audio) return;

  button.addEventListener('click', () => {
    if (audio.paused) {
      audio.play();
      button.classList.add('is-playing');
    } else {
      audio.pause();
      button.classList.remove('is-playing');
    }
  });

  audio.addEventListener('ended', () => {
    button.classList.remove('is-playing');
  });
});
