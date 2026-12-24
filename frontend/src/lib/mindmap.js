/** Working out where each mind map node goes, and how much of the plan is done. */

export const NODE = { width: 220, height: 62, gapX: 56, gapY: 14 };
const PAD = 24;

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
 * Lay the map out from left to right. Open nodes sit halfway down their children.
 * Returns each visible node with its position, its parent and its main branch number.
 */
export function layout(root, folded) {
  const nodes = [];
  let nextY = PAD;
  let deepest = 0;

  const place = (node, depth, branch, parent) => {
    const placed = { node, depth, branch, parent, x: PAD + depth * (NODE.width + NODE.gapX) };
    nodes.push(placed);
    deepest = Math.max(deepest, depth);
    const children = folded.has(node.id) ? [] : node.children;
    if (!children.length) {
      placed.y = nextY;
      nextY += NODE.height + NODE.gapY;
    } else {
      const placedChildren = children.map((child, i) => place(child, depth + 1, depth ? branch : i, placed));
      placed.y = (placedChildren[0].y + placedChildren.at(-1).y) / 2;
    }
    return placed;
  };

  place(root, 0, 0, null);
  return {
    nodes,
    width: 2 * PAD + (deepest + 1) * NODE.width + deepest * NODE.gapX,
    height: nextY - NODE.gapY + PAD,
  };
}
