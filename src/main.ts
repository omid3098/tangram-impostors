import { createEngine } from './engine/scene';
import { mountApp } from './ui/app';

const root = document.querySelector<HTMLElement>('#app')!;
const viewport = root.querySelector<HTMLElement>('#viewport-host')!;
try {
  const engine = await createEngine(viewport);
  const disposeUi = mountApp(root, engine);

  window.addEventListener('pagehide', function onPageHide(event) {
    if (event.persisted) return;
    window.removeEventListener('pagehide', onPageHide);
    disposeUi();
    engine.dispose();
  });
} catch (error) {
  console.error(error);
  const fa = document.documentElement.lang === 'fa';
  const message = document.createElement('p');
  message.textContent = fa ? 'دموی سه‌بعدی روی این مرورگر اجرا نشد.' : 'This browser couldn’t start the 3D demo.';
  const link = document.createElement('a');
  link.href = 'https://github.com/omid3098/tangram-impostors#readme';
  link.textContent = fa ? 'عکس‌ها و کد رو توی گیت‌هاب ببینید' : 'View screenshots and source on GitHub';
  link.style.color = 'inherit';
  message.append(' ', link);
  root.replaceChildren(message);
}
