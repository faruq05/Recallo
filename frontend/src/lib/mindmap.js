/** Working out where each mind map node goes, and how much of the plan is done. */

export const NODE = { width: 220, height: 62, gapX: 32, gapY: 18, level: 56, indent: 28, longPad: 24, longGapX: 56, longGapY: 14 };
// Room around the map, so there is space to drag a box left or up.
const PAD = 60;

/** The steps (nodes without children) under a node, or the node itself. */
export const stepsOf = (node) => (node.children.length ? node.children.flatMap(stepsOf) : [node.id]);

export const minutesOf = (node) =>
  node.children.length ? node.children.reduce((sum, child) => sum + minutesOf(child), 0) : node.minutes || 0;

export const formatMinutes = (minutes) => {
  if (minutes < 60) return `${minutes} min`;
  const rest = minutes % 60;
  return `${Math.floor(minutes / 60)} h${rest ? ` ${rest} min` : ""}`;
};

/** IDs of every node that can be folded, optionally only those below the main branches. */
export const foldable = (branches, skipMain = false) =>
  branches.flatMap((node) => [
    ...(node.children.length && !skipMain ? [node.id] : []),
    ...foldable(node.children),
  ]);

/**
 * Lay the map out as a tree: the title on top, the main branches spread side by side,
 * and each branch's steps stacked under it, indented one level at a time.
 * Returns each visible node with its position, its parent and its main branch number.
 */
export function layout(root, folded) {
  const nodes = [];
  let nextY = 0;
  let right = 0;

  const place = (node, depth, branch, parent, x) => {
    const placed = { node, depth, branch, parent, x, y: nextY };
    nodes.push(placed);
    nextY += NODE.height + NODE.gapY;
    right = Math.max(right, x + NODE.width);
    if (!folded.has(node.id)) {
      node.children.forEach((child) => place(child, depth + 1, branch, placed, x + NODE.indent));
    }
  };

  const top = { node: root, depth: 0, branch: 0, parent: null, x: PAD, y: PAD };
  nodes.push(top);
  let left = PAD;
  const columns = root.children.map((child, i) => {
    const x = left;
    nextY = PAD + NODE.height + NODE.level;
    right = x;
    place(child, 1, i, top, x);
    left = right + NODE.gapX;
    return x;
  });
  if (columns.length) top.x = (columns[0] + columns.at(-1)) / 2;
  return { nodes };
}

/**
 * The layout for phones: left to right, one step under another, so the map is
 * long rather than wide. Open nodes sit halfway down their children.
 */
export function longLayout(root, folded) {
  const nodes = [];
  let nextY = NODE.longPad;

  const place = (node, depth, branch, parent) => {
    const placed = { node, depth, branch, parent, x: NODE.longPad + depth * (NODE.width + NODE.longGapX) };
    nodes.push(placed);
    const children = folded.has(node.id) ? [] : node.children;
    if (!children.length) {
      placed.y = nextY;
      nextY += NODE.height + NODE.longGapY;
    } else {
      const placedChildren = children.map((child, i) => place(child, depth + 1, depth ? branch : i, placed));
      placed.y = (placedChildren[0].y + placedChildren.at(-1).y) / 2;
    }
    return placed;
  };

  place(root, 0, 0, null);
  return { nodes };
}

/**
 * Apply the student's own arrangement. Moving a box carries the boxes under it,
 * so a node's shift is its own offset plus those of its parents.
 */
export function arrange(nodes, offsets, pad = PAD) {
  const placed = new Map();
  // Parents always come before their children.
  for (const item of nodes) {
    const parent = item.parent && placed.get(item.parent.node.id);
    const own = offsets[item.node.id];
    const dx = (parent?.dx ?? 0) + (own?.x ?? 0);
    const dy = (parent?.dy ?? 0) + (own?.y ?? 0);
    placed.set(item.node.id, { ...item, parent, dx, dy, x: item.x + dx, y: item.y + dy });
  }
  const list = [...placed.values()];
  // Folding can leave a moved box past the left or top edge; shift everything back in.
  const shiftX = Math.max(0, -Math.min(...list.map((n) => n.x)));
  const shiftY = Math.max(0, -Math.min(...list.map((n) => n.y)));
  for (const item of list) {
    item.x += shiftX;
    item.y += shiftY;
  }
  return {
    nodes: list,
    width: Math.max(...list.map((n) => n.x)) + NODE.width + pad,
    height: Math.max(...list.map((n) => n.y)) + NODE.height + pad,
  };
}
