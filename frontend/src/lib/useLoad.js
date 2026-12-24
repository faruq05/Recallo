import { useCallback, useEffect, useRef, useState } from "react";

/** Load page data. `load` must keep the same identity between renders. */
export function useLoad(load) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const latest = useRef(0);

  const reload = useCallback(async () => {
    const run = ++latest.current;
    setError(null);
    try {
      const result = await load();
      if (run === latest.current) setData(result);
    } catch (problem) {
      if (run === latest.current) setError(problem);
    }
  }, [load]);

  useEffect(() => {
    const runs = latest;
    setData(null);
    reload();
    return () => { runs.current++; };
  }, [reload]);

  return { data, setData, error, reload };
}
