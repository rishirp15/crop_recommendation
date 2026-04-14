/* MahaCrop v2 — main.js */

// Slider value display
function sv(input, spanId) {
  document.getElementById(spanId).textContent = input.value;
}

// pH indicator update
function updatePh(val) {
  const v = parseFloat(val);
  let color = '#F9A825';
  if (v < 5.5)      color = '#E65100';
  else if (v < 6.5) color = '#F9A825';
  else if (v <= 7.5) color = '#1B5E20';
  else               color = '#1565C0';
  document.getElementById('phv').style.color = color;
}

// Form submission feedback
document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('predictForm');
  if (form) {
    form.addEventListener('submit', () => {
      const btn  = form.querySelector('#submitBtn');
      const text = form.querySelector('#submitText');
      if (text) text.textContent = '⏳ Analysing field conditions...';
      if (btn)  btn.disabled = true;
    });
  }
});
