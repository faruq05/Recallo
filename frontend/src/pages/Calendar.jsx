import { useCallback, useEffect, useMemo, useState } from "react";
import { DragDropContext, Draggable, Droppable } from "@hello-pangea/dnd";
import { Check, ChevronLeft, ChevronRight, Plus, RotateCcw } from "lucide-react";
import IconButton from "../components/IconButton";
import TaskModal from "../components/TaskModal";
import { dayKey, fromKey, monthDays, moveToDay } from "../lib/calendar";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useAuth } from "../context/AuthContext";
import { useFeedback } from "../context/FeedbackContext";
import "../calendar.css";

const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const CARDS_PER_DAY = 3;
const STATUS = { todo: "To Do", on_hold: "On Hold", completed: "Completed" };

const timeOf = (task) => new Date(task.due_date).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
const isLate = (task) => task.status !== "completed" && new Date(task.due_date) < new Date();
const tone = (task) => `status-${task.status} ${isLate(task) ? "late" : ""}`;

/** To-dos laid out on the days they are due. */
export default function Calendar() {
  const { userId } = useAuth();
  const { notify } = useFeedback();
  const [selected, setSelected] = useState(() => dayKey(new Date()));
  const [tasks, setTasks] = useState([]);
  const [editing, setEditing] = useState(null);
  const [title, setTitle] = useState("");
  const [time, setTime] = useState("09:00");
  const [adding, setAdding] = useState(false);

  const month = selected.slice(0, 7);
  const days = useMemo(() => {
    const [year, number] = month.split("-").map(Number);
    return monthDays(year, number - 1);
  }, [month]);

  const load = useCallback(async () => {
    const end = new Date(days.at(-1));
    end.setDate(end.getDate() + 1);
    try {
      setTasks(await read(supabase.from("todos").select("*").eq("user_id", userId)
        .gte("due_date", days[0].toISOString()).lt("due_date", end.toISOString())
        .order("due_date")));
    } catch (error) {
      notify(error.message, "danger");
    }
  }, [days, userId, notify]);

  useEffect(() => { load(); }, [load]);

  const byDay = useMemo(() => {
    const groups = {};
    for (const task of tasks) (groups[dayKey(new Date(task.due_date))] ||= []).push(task);
    return groups;
  }, [tasks]);

  /** Show the change at once, and put things back if saving fails. */
  const change = async (task, values) => {
    setTasks((list) => list.map((t) => (t.id === task.id ? { ...t, ...values } : t))
      .sort((a, b) => new Date(a.due_date) - new Date(b.due_date)));
    try {
      await read(supabase.from("todos").update(values).eq("id", task.id));
    } catch (error) {
      notify(error.message, "danger");
      load();
    }
  };

  const onDragEnd = ({ source, destination, draggableId }) => {
    if (!destination || destination.droppableId === source.droppableId) return;
    const task = tasks.find((t) => t.id === draggableId);
    if (task) change(task, { due_date: moveToDay(task.due_date, destination.droppableId) });
  };

  const add = async (event) => {
    event.preventDefault();
    if (!title.trim() || adding) return;
    const due = fromKey(selected);
    const [hours, minutes] = (time || "09:00").split(":").map(Number);
    due.setHours(hours, minutes);
    setAdding(true);
    try {
      await read(supabase.from("todos").insert({
        user_id: userId, title: title.trim(), due_date: due.toISOString(), status: "todo",
      }));
      setTitle("");
      await load();
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setAdding(false);
    }
  };

  const goMonth = (step) => {
    const date = fromKey(`${month}-01`);
    date.setMonth(date.getMonth() + step);
    setSelected(dayKey(date));
  };

  const today = dayKey(new Date());
  const heading = fromKey(`${month}-01`).toLocaleDateString([], { month: "long", year: "numeric" });
  const dayTasks = byDay[selected] || [];

  return (
    <div className="page">
      <div className="container-fluid calendar">
        <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
          <h2 className="grad_text mb-0">Calendar</h2>
          <div className="d-flex align-items-center gap-2">
            <IconButton label="Previous month" onClick={() => goMonth(-1)}><ChevronLeft /></IconButton>
            <h5 className="mb-0 calendar-month" aria-live="polite">{heading}</h5>
            <IconButton label="Next month" onClick={() => goMonth(1)}><ChevronRight /></IconButton>
            <button type="button" className="btn btn-sm btn-outline-light" onClick={() => setSelected(today)}>Today</button>
          </div>
        </div>

        <DragDropContext onDragEnd={onDragEnd}>
          <div className="calendar-grid">
            {WEEKDAYS.map((name) => <div key={name} className="calendar-weekday">{name}</div>)}
            {days.map((date) => {
              const key = dayKey(date);
              const list = byDay[key] || [];
              return (
                <Droppable droppableId={key} key={key}>
                  {(provided, snapshot) => (
                    <div
                      ref={provided.innerRef}
                      {...provided.droppableProps}
                      className={[
                        "calendar-day", key.startsWith(month) ? "" : "outside", key === selected ? "selected" : "",
                        key === today ? "today" : "", snapshot.isDraggingOver ? "over" : "",
                      ].join(" ")}
                      onClick={() => setSelected(key)}
                    >
                      <button type="button" className="calendar-number" aria-pressed={key === selected}
                        aria-label={`${date.toLocaleDateString([], { dateStyle: "full" })}, ${list.length} tasks`}>
                        {date.getDate()}
                      </button>
                      {list.slice(0, CARDS_PER_DAY).map((task, index) => (
                        <Draggable key={task.id} draggableId={task.id} index={index}>
                          {(drag) => (
                            <div
                              ref={drag.innerRef}
                              {...drag.draggableProps}
                              {...drag.dragHandleProps}
                              className={`calendar-card ${tone(task)}`}
                              title={`${task.title}, ${timeOf(task)}, ${STATUS[task.status]}`}
                              onClick={(e) => { e.stopPropagation(); setSelected(key); setEditing(task); }}
                              onKeyDown={(e) => e.key === "Enter" && setEditing(task)}
                            >
                              {task.title}
                            </div>
                          )}
                        </Draggable>
                      ))}
                      {list.length > CARDS_PER_DAY && <span className="calendar-more">+{list.length - CARDS_PER_DAY} more</span>}
                      {provided.placeholder}
                    </div>
                  )}
                </Droppable>
              );
            })}
          </div>
        </DragDropContext>

        <section className="calendar-agenda" aria-label="Selected day">
          <h5>{fromKey(selected).toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" })}</h5>
          {dayTasks.length === 0 && <p className="text-white-50">Nothing scheduled.</p>}
          <ul className="list-unstyled">
            {dayTasks.map((task) => (
              <li key={task.id} className={`calendar-row ${tone(task)}`}>
                <button type="button" className="link-btn text-start flex-grow-1" onClick={() => setEditing(task)}>
                  <span className="calendar-row-title">{task.title}</span>
                  <small className="d-block text-white-50">
                    {timeOf(task)} · {STATUS[task.status]}{isLate(task) ? " · Overdue" : ""}
                  </small>
                </button>
                <IconButton
                  label={task.status === "completed" ? `Reopen ${task.title}` : `Complete ${task.title}`}
                  onClick={() => change(task, { status: task.status === "completed" ? "todo" : "completed" })}
                >
                  {task.status === "completed" ? <RotateCcw size={18} /> : <Check size={18} />}
                </IconButton>
              </li>
            ))}
          </ul>
          <form className="d-flex flex-wrap gap-2" onSubmit={add}>
            <input className="form-control calendar-title" aria-label="Task title" placeholder="Add a task on this day"
              maxLength={200} value={title} onChange={(e) => setTitle(e.target.value)} />
            <input type="time" className="form-control w-auto" aria-label="Task time" value={time}
              onChange={(e) => setTime(e.target.value)} />
            <button type="submit" className="btn btn-cs" disabled={adding || !title.trim()}><Plus size={18} /> Add</button>
          </form>
        </section>
      </div>
      <TaskModal task={editing} onClose={() => setEditing(null)} onChanged={load} />
    </div>
  );
}
