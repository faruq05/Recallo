import { supabase } from "./supabase";

const BUCKET = "avatars";
const SIZE = 256;
const MAX_SOURCE_BYTES = 8 * 1024 * 1024;

/** The picture to show: the uploaded one, else the one from Google or GitHub. */
export function avatarUrl(user) {
  const { avatar, avatar_url: fromProvider } = user?.user_metadata ?? {};
  if (avatar) return supabase.storage.from(BUCKET).getPublicUrl(avatar).data.publicUrl;
  return fromProvider || "";
}

/* Crop to a square and shrink, so uploads stay small and carry no photo metadata. */
async function square(file) {
  const image = await createImageBitmap(file).catch(() => {
    throw new Error("That file is not a picture Recallo can read.");
  });
  const side = Math.min(image.width, image.height);
  const canvas = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
  const context = canvas.getContext("2d");
  context.fillStyle = "#fff";
  context.fillRect(0, 0, SIZE, SIZE);
  context.drawImage(image, (image.width - side) / 2, (image.height - side) / 2, side, side, 0, 0, SIZE, SIZE);
  image.close();
  return new Promise((resolve, reject) => canvas.toBlob(
    (blob) => (blob ? resolve(blob) : reject(new Error("Could not prepare the picture."))), "image/jpeg", 0.88));
}

async function removeOthers(userId, keep) {
  const { data } = await supabase.storage.from(BUCKET).list(userId);
  const old = (data ?? []).map((f) => `${userId}/${f.name}`).filter((path) => path !== keep);
  if (old.length) await supabase.storage.from(BUCKET).remove(old);
}

export async function uploadAvatar(user, file) {
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) throw new Error("Choose a JPG, PNG or WebP picture.");
  if (file.size > MAX_SOURCE_BYTES) throw new Error("That picture is larger than 8 MB.");
  const path = `${user.id}/${Date.now()}.jpg`;
  const uploaded = await supabase.storage.from(BUCKET).upload(path, await square(file), { contentType: "image/jpeg" });
  if (uploaded.error) throw new Error(uploaded.error.message);
  const saved = await supabase.auth.updateUser({ data: { avatar: path } });
  if (saved.error) throw new Error(saved.error.message);
  await removeOthers(user.id, path);
}

export async function removeAvatar(user) {
  const saved = await supabase.auth.updateUser({ data: { avatar: null, avatar_url: null } });
  if (saved.error) throw new Error(saved.error.message);
  await removeOthers(user.id);
}
