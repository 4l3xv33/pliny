(define (domain pliny-home)
  (:requirements :strips :typing)
  (:types item station)
  (:predicates
    (robot-at ?s - station)
    (connected ?from ?to - station)
    (surface ?s - station)
    (container ?s - station)
    (accessible ?s - station)
    (openable ?s - station)
    (is_open ?s - station)
    (closed ?s - station)
    (item-at ?i - item ?s - station)
    (item_on ?i - item ?s - station)
    (item_in ?i - item ?s - station)
    (gripper_free)
    (robot_carrying ?i - item))

  (:action move
    :parameters (?from ?to - station)
    :precondition (and (robot-at ?from) (connected ?from ?to))
    :effect (and (not (robot-at ?from)) (robot-at ?to)))
  (:action grab
    :parameters (?i - item ?s - station)
    :precondition (and (robot-at ?s) (item-at ?i ?s) (accessible ?s) (gripper_free))
    :effect (and (robot_carrying ?i) (not (gripper_free))
                 (not (item-at ?i ?s)) (not (item_on ?i ?s)) (not (item_in ?i ?s))))
  (:action place_on
    :parameters (?i - item ?s - station)
    :precondition (and (robot-at ?s) (robot_carrying ?i) (surface ?s))
    :effect (and (not (robot_carrying ?i)) (gripper_free) (item-at ?i ?s) (item_on ?i ?s)))
  (:action place_in
    :parameters (?i - item ?s - station)
    :precondition (and (robot-at ?s) (robot_carrying ?i) (container ?s) (is_open ?s))
    :effect (and (not (robot_carrying ?i)) (gripper_free) (item-at ?i ?s) (item_in ?i ?s)))
  (:action open
    :parameters (?s - station)
    :precondition (and (robot-at ?s) (openable ?s) (closed ?s) (gripper_free))
    :effect (and (not (closed ?s)) (is_open ?s) (accessible ?s)))
  (:action close
    :parameters (?s - station)
    :precondition (and (robot-at ?s) (openable ?s) (is_open ?s) (gripper_free))
    :effect (and (not (is_open ?s)) (not (accessible ?s)) (closed ?s)))
)
