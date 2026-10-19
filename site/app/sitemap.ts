import type { MetadataRoute } from 'next';

const origin = 'https://viascope-student-pathways.poorvabangad.chatgpt.site';
export default function sitemap(): MetadataRoute.Sitemap {
  return ['/', '/explore', '/for-educators', '/methodology', '/privacy'].map(path => ({ url: `${origin}${path}`, changeFrequency: path === '/' || path === '/explore' ? 'monthly' : 'yearly', priority: path === '/' ? 1 : path === '/explore' ? .9 : .6 }));
}
