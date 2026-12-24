import { useCallback, useState } from "react";
import { DragDropContext, Draggable, Droppable } from "@hello-pangea/dnd";
import DatePicker from "react-datepicker";
import "react-datepicker/dist/react-datepicker.css";
import { CalendarClock, Check, Plus } from "lucide-react";
import Loaded from "../components/Loaded";
import TaskModal from "../components/TaskModal";
import { LANES } from "../lib/tasks";
import { read } from "../lib/data";
import { formatTime } from "../lib/study";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";
import { useAuth } from "../context/AuthContext";
import { useFeedback } from "../context/FeedbackContext";

const blank = () => ({ title: "", description: "", due_date: new Date() });

const group = (tasks) => Object.fromEntries(LANES.map(({ id }) => [id, tasks.filter((t) => t.status === id)]));

function Card({ task, dragging, onOpen, onDone }) {
  const done = task.status === "completed";
  const due = new Date(task.due_date);
  const late = !done && due < new Date().setHours(0, 0, 0, 0);
  const today = !done && due.toDateString() === new Date().toDateString();
  return (
    <div className={`task ${done ? "done" : ""} ${dragging ? "dragging" : ""}`}>
      <button type="button" className="task-open" onClick={onOpen}>
        <strong className="break">{task.title}</strong>
        {task.description && <span className="clamp small muted">{task.description}</span>}
      </button>
      <div className="row-flex between">
        <span className={`small row-flex ${late ? "bad" : today ? "accent" : "muted"}`}><CalendarClock size={14} />{late ? "Overdue: " : today ? "Today: " : ""}{formatTime(task.due_date)}</span>
        {!done && <button type="button" className="tick" aria-label={`Mark ${task.title} as completed`} title="Mark as completed" onClick={onDone}><Check size={15} /></button>}
      </div>
    </div>
  );
}

export default function Todo() {
  const { userId } = useAuth();
  const { notify } = useFeedback();
  const [draft, setDraft] = useState(blank);
  const [saving, setSaving] = useState(false);
  const [selected, setSelected] = useState(null);

  const load = useCallback(async () =>
    group(await read(supabase.from("todos").select("*").eq("user_id", userId).order("created_at"))), [userId]);
  const state = useLoad(load);
  const { data: tasks, setData: setTasks, reload } = state;

  /** Move a card at once, and put it back if the save fails. */
  const move = async (from, fromIndex, to, toIndex) => {
    if (from === to && fromIndex === toIndex) return;
    const before = tasks;
    const task = before[from][fromIndex];
    const next = { ...before, [from]: before[from].filter((_, i) => i !== fromIndex) };
    const target = [...next[to]];
    target.splice(toIndex, 0, { ...task, status: to });
    setTasks({ ...next, [to]: target });
    if (from === to) return;
    try {
      await read(supabase.from("todos").update({ status: to }).eq("id", task.id));
    } catch (error) {
      setTasks(before);
      notify(error.message, "danger");
    }
  };

  const run = async (query) => {
    setSaving(true);
    try {
      await read(query);
      await reload();
      return true;
    } catch (error) {
      notify(error.message, "danger");
      return false;
    } finally {
      setSaving(false);
    }
  };

  const add = async (event) => {
    event.preventDefault();
    if (!draft.title.trim() || !draft.due_date) return;
    const saved = await run(supabase.from("todos").insert({
      user_id: userId, title: draft.title.trim(), description: draft.description.trim(), due_date: draft.due_date.toISOString(), status: "todo",
    }));
    if (saved) setDraft(blank());
  };

  const total = tasks ? Object.values(tasks).flat().length : 0;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>To-do Board</h1>
          <p>{total ? `${tasks.completed.length} of ${total} done. Drag cards between lists, or tap one to edit it.` : "Plan your study tasks and deadlines."}</p>
        </div>
      </header>

      <form className="panel task-form" onSubmit={add}>
        <label className="field"><span>Task</span>
          <input type="text" className="form-control" placeholder="Review chapter 4" maxLength={200} value={draft.title}
            onChange={(e) => setDraft((d) => ({ ...d, title: e.target.value }))} /></label>
        <label className="field"><span>Details</span>
          <input type="text" className="form-control" placeholder="Optional" value={draft.description}
            onChange={(e) => setDraft((d) => ({ ...d, description: e.target.value }))} /></label>
        <label className="field" htmlFor="new-due"><span>Due</span>
          <DatePicker id="new-due" selected={draft.due_date} onChange={(date) => setDraft((d) => ({ ...d, due_date: date }))}
            className="form-control" showTimeSelect dateFormat="Pp" autoComplete="off" /></label>
        <button className="btn btn-cs" disabled={saving || !draft.title.trim() || !draft.due_date}><Plus size={18} /> Add task</button>
      </form>

      <Loaded state={state} label="Loading tasks">
        {() => (
          <DragDropContext onDragEnd={({ source, destination }) =>
            destination && move(source.droppableId, source.index, destination.droppableId, destination.index)}>
            <div className="lanes">
              {LANES.map((lane) => (
                <Droppable droppableId={lane.id} key={lane.id}>
                  {(drop, dropState) => (
                    <section className={`lane ${lane.id} ${dropState.isDraggingOver ? "over" : ""}`} ref={drop.innerRef} {...drop.droppableProps} aria-label={lane.title}>
                      <h2><i />{lane.title}<span className="chip num push">{tasks[lane.id].length}</span></h2>
                      {tasks[lane.id].length === 0 && !dropState.isDraggingOver && <p className="small muted lane-hint">{lane.hint}</p>}
                      {tasks[lane.id].map((task, index) => (
                        <Draggable key={task.id} draggableId={String(task.id)} index={index} disableInteractiveElementBlocking>
                          {(drag, dragState) => (
                            <div ref={drag.innerRef} {...drag.draggableProps} {...drag.dragHandleProps} role="group" className="task-slot">
                              <Card task={task} dragging={dragState.isDragging}
                                onOpen={() => setSelected(task)}
                                onDone={() => move(lane.id, index, "completed", 0)} />
                            </div>
                          )}
                        </Draggable>
                      ))}
                      {drop.placeholder}
                    </section>
                  )}
                </Droppable>
              ))}
            </div>
          </DragDropContext>
        )}
      </Loaded>

      <TaskModal task={selected} onClose={() => setSelected(null)} onChanged={reload} />
    </div>
  );
}
