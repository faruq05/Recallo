/** Find pinned words in a rendered message, ignoring how they were wrapped onto lines. */
export function findRange(element, text) {
  const wanted = text.replace(/\s+/g, "");
  if (!wanted) return null;
  const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
  let joined = "";
  const places = []; // one [node, offset] for every character in `joined`
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    for (let i = 0; i < node.data.length; i += 1) {
      if (/\s/.test(node.data[i])) continue;
      joined += node.data[i];
      places.push([node, i]);
    }
  }
  const start = joined.indexOf(wanted);
  if (start === -1) return null;
  const range = document.createRange();
  range.setStart(...places[start]);
  const [node, offset] = places[start + wanted.length - 1];
  range.setEnd(node, offset + 1);
  return range;
}
