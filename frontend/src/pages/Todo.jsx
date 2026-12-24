// Todo.jsx
import React, { useEffect, useState, useCallback } from "react";
import { supabase } from "../lib/supabase";
import { useAuth } from "../context/AuthContext";
import { useFeedback } from "../context/FeedbackContext";
import { DragDropContext, Droppable, Draggable } from "@hello-pangea/dnd";
import DatePicker from "react-datepicker";
import "react-datepicker/dist/react-datepicker.css";
import { Modal, Button } from "react-bootstrap";
import "bootstrap/dist/css/bootstrap.min.css";
import { Plus } from "lucide-react";
import { Trash } from "lucide-react";
import { Save } from "lucide-react";

const lanes = [
  { id: "todo", title: "To Do" },
  { id: "on_hold", title: "On Hold" },
  { id: "completed", title: "Completed" },
];

const Todo = () => {
  const { user, userId } = useAuth();
  const { notify, confirm } = useFeedback();

  const [tasks, setTasks] = useState({
    todo: [],
    on_hold: [],
    completed: [],
  });

  const [newTask, setNewTask] = useState({
    title: "",
    description: "",
    due_date: new Date(),
  });

  const [selectedTask, setSelectedTask] = useState(null);
  const [showModal, setShowModal] = useState(false);

  const fetchTasks = useCallback(async () => {
    if (!userId) return;

    const { data: fetchedTasks, error } = await supabase
      .from("todos")
      .select("*")
      .eq("user_id", userId)
      .order("created_at", { ascending: true });

    if (error) {
      notify(error.message, "danger");
      return;
    }

    const grouped = {
      todo: [],
      on_hold: [],
      completed: [],
    };

    fetchedTasks.forEach((task) => {
      if (!grouped[task.status]) grouped[task.status] = [];
      grouped[task.status].push(task);
    });

    setTasks(grouped);
  }, [userId, notify]);

  useEffect(() => {
    fetchTasks();
  }, [fetchTasks]);

  const onDragEnd = async (result) => {
    if (!result.destination) return;

    const { source, destination, draggableId } = result;

    if (
      source.droppableId === destination.droppableId &&
      source.index === destination.index
    ) {
      return;
    }

    const movedTask = tasks[source.droppableId].find(
      (task) => task.id.toString() === draggableId
    );
    if (!movedTask) return;

    const newSourceTasks = Array.from(tasks[source.droppableId]);
    newSourceTasks.splice(source.index, 1);

    const newDestTasks = Array.from(tasks[destination.droppableId]);
    newDestTasks.splice(destination.index, 0, {
      ...movedTask,
      status: destination.droppableId,
    });

    const { error } = await supabase
      .from("todos")
      .update({ status: destination.droppableId })
      .eq("id", movedTask.id);

    if (error) {
      notify(error.message, "danger");
      return;
    }

    setTasks((prev) => ({
      ...prev,
      [source.droppableId]: newSourceTasks,
      [destination.droppableId]: newDestTasks,
    }));
  };

  const addTask = async () => {
    if (!newTask.title.trim()) return;

    const { error } = await supabase.from("todos").insert({
      user_id: userId,
      title: newTask.title.trim(),
      description: newTask.description.trim(),
      due_date: newTask.due_date.toISOString(),
      status: "todo",
    });

    if (error) {
      notify(error.message, "danger");
      return;
    }

    setNewTask({ title: "", description: "", due_date: new Date() });
    fetchTasks();
  };

  const openModal = (task) => {
    setSelectedTask({ ...task, due_date: new Date(task.due_date) });
    setShowModal(true);
  };

  const handleUpdateTask = async () => {
    const { error } = await supabase
      .from("todos")
      .update({
        description: selectedTask.description,
        due_date: selectedTask.due_date.toISOString(),
      })
      .eq("id", selectedTask.id);

    if (error) notify(error.message, "danger");
    else {
      setShowModal(false);
      fetchTasks();
    }
  };

  const handleDeleteTask = async () => {
    if (!(await confirm("Delete this task?"))) return;
    const { error } = await supabase
      .from("todos")
      .delete()
      .eq("id", selectedTask.id);
    if (error) notify(error.message, "danger");
    else {
      setShowModal(false);
      fetchTasks();
    }
  };

  return (
    <div className="page">
      <div className="container">
          <div className="row justify-content-center align-items-center mt-4">
            <div className="col-xl-12">
              <div className="chat-header text-center mb-4">
                <h2 className="grad_text">
                  Hello
                  {user?.user_metadata?.full_name
                    ? `, ${user.user_metadata.full_name}`
                    : ""}
                  ! Manage Your Task
                </h2>
              </div>
            </div>
            <div className="col-xl-12">
              <div className="mb-4 d-flex gap-3 flex-wrap align-items-center justify-content-center task_box">
                <input
                  type="text"
                  className="form-control"
                  placeholder="Task Title"
                  aria-label="Task title"
                  maxLength={200}
                  style={{ maxWidth: "250px" }}
                  value={newTask.title}
                  onChange={(e) =>
                    setNewTask((prev) => ({ ...prev, title: e.target.value }))
                  }
                />
                <input
                  type="text"
                  className="form-control"
                  placeholder="Description"
                  aria-label="Task description"
                  style={{ maxWidth: "300px" }}
                  value={newTask.description}
                  onChange={(e) =>
                    setNewTask((prev) => ({
                      ...prev,
                      description: e.target.value,
                    }))
                  }
                />
                <DatePicker
                  selected={newTask.due_date}
                  onChange={(date) =>
                    setNewTask((prev) => ({ ...prev, due_date: date }))
                  }
                  className="form-control"
                  showTimeSelect
                  dateFormat="Pp"
                />
                <button className="btn btn-cs" onClick={addTask}>
                  <Plus /> Add Task
                </button>
              </div>

              <DragDropContext onDragEnd={onDragEnd}>
                <div className="d-flex gap-3 flex-grow-1 justify-content-center draggercard">
                  {lanes.map((lane) => (
                    <Droppable droppableId={lane.id} key={lane.id}>
                      {(provided) => (
                        <div
                          className="todocard p-3"
                          style={{ width: "320px", minHeight: "500px" }}
                          ref={provided.innerRef}
                          {...provided.droppableProps}
                        >
                          <h5 className="text-white mb-3">{lane.title}</h5>
                          {tasks[lane.id].map((task, index) => (
                            <Draggable
                              key={task.id}
                              draggableId={task.id.toString()}
                              index={index}
                            >
                              {(provided) => (
                                <div
                                  className="card mb-2"
                                  ref={provided.innerRef}
                                  {...provided.draggableProps}
                                  {...provided.dragHandleProps}
                                  onClick={() => openModal(task)}
                                >
                                  <div className="card-body p-2">
                                    <h6 className="card-title">{task.title}</h6>
                                    <hr/>
                                    <p className="card-text mb-1">
                                      {task.description.length > 150
                                        ? `${task.description.slice(0, 150)}...`
                                        : task.description}
                                    </p>
                                    <small className="text-muted">
                                      Due:{" "}
                                      {task.due_date
                                        ? new Date(
                                            task.due_date
                                          ).toLocaleString()
                                        : "N/A"}
                                    </small>
                                  </div>
                                </div>
                              )}
                            </Draggable>
                          ))}
                          {provided.placeholder}
                        </div>
                      )}
                    </Droppable>
                  ))}
                </div>
              </DragDropContext>
            </div>
          </div>
        </div>

      {/* Task Edit Modal */}
      <Modal show={showModal} onHide={() => setShowModal(false)} centered dialogClassName="modal-dialog modal-dialog-scrollable">
        <Modal.Header closeButton>
          <Modal.Title>{selectedTask?.title}</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          <textarea
            className="form-control mb-3"
            rows={10}
            value={selectedTask?.description || ""}
            onChange={(e) =>
              setSelectedTask((prev) => ({
                ...prev,
                description: e.target.value,
              }))
            }
          />
          <label>
            <strong>Update Due Date & Time:</strong>
          </label>
          <DatePicker
            selected={selectedTask?.due_date}
            onChange={(date) =>
              setSelectedTask((prev) => ({ ...prev, due_date: date }))
            }
            className="form-control"
            showTimeSelect
            dateFormat="Pp"
          />
        </Modal.Body>
        <Modal.Footer>
          <Button variant="danger" onClick={handleDeleteTask} aria-label="Delete task">
            <Trash />
          </Button>
          <Button variant="success" onClick={handleUpdateTask} aria-label="Save task">
            <Save />
          </Button>
        </Modal.Footer>
      </Modal>
    </div>
  );
};

export default Todo;
