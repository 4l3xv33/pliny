#include "event_panel.hpp"

#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QProcess>
#include <QPushButton>
#include <QPlainTextEdit>
#include <QScrollBar>
#include <QTimer>
#include <QVBoxLayout>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>

namespace pliny
{
EventPanel::EventPanel(QWidget * parent)
: Panel(parent), filter_(new QLineEdit(this)), history_(new QPlainTextEdit(this))
{
  filter_->setPlaceholderText(tr("Filter events…"));
  filter_->setClearButtonEnabled(true);
  history_->setReadOnly(true);
  history_->setMinimumHeight(225);
  history_->setMinimumWidth(330);
  history_->setMaximumBlockCount(500);
  history_->setPlaceholderText(tr("Waiting for PLINY events…"));
  auto * layout = new QVBoxLayout(this);
  layout->setContentsMargins(2, 2, 2, 2);
  layout->addWidget(filter_);
  layout->addWidget(history_);

  const auto source = qEnvironmentVariable("PLINY_EXPORT_SOURCE");
  const auto default_map = qEnvironmentVariable("PLINY_DEFAULT_MAP_DIR");
  if (!source.isEmpty() && !default_map.isEmpty()) {
    auto * save = new QPushButton(tr("Export map…"), this);
    auto * timer = new QTimer(this);
    auto * worker = new QProcess(this);
    save->setEnabled(false);
    save->setToolTip(tr("Available when Stretch finishes exploring."));
    layout->addWidget(save);

    connect(timer, &QTimer::timeout, this, [source, save, timer]() {
      // The exploration process writes this final status after its map bundle.
      QFile run(QDir(source).filePath("live-run.json"));
      if (!run.open(QIODevice::ReadOnly)) {
        return;
      }
      auto status = QJsonDocument::fromJson(run.readAll()).object()["status"].toString();
      if (status == "finished") {
        QDir directory(source);
        for (const auto * name : {"map.yaml", "map.pgm", "rooms.json", "semantic-map.json",
          "semantic-surfaces.ply", "survey-state.npz", "slam-surfaces.npz", "surface-votes.npz",
          "exploration.json"})
        {
          const QFileInfo artifact(directory.filePath(name));
          if (!artifact.isFile() || artifact.size() == 0) {
            return;
          }
        }
        timer->stop();
        save->setToolTip(tr("Export the completed occupancy map, 3D survey and room outlines."));
        save->setEnabled(true);
      }
    });
    timer->start(1000);

    connect(save, &QPushButton::clicked, this, [this, save, worker, source, default_map]() {
      auto folder = QFileDialog::getExistingDirectory(this, tr("Export PLINY map to directory"), default_map);
      if (folder.isEmpty()) {
        return;
      }
      QStringList args{"-m", "pliny_launch.export_map", source, folder};
      if (QFileInfo::exists(QDir(folder).filePath("map.yaml"))) {
        const auto answer = QMessageBox::question(this, tr("Replace saved map?"),
          tr("Replace the saved occupancy map, 3D survey and room outlines in %1?").arg(folder),
          QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel);
        if (answer != QMessageBox::Yes) {
          return;
        }
        args.append("--replace");
      }
      save->setEnabled(false);
      worker->setProperty("destination", folder);
      worker->start("python3", args);
    });
    connect(worker, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
      [this, save, worker](int code, QProcess::ExitStatus status) {
        save->setEnabled(true);
        if (status == QProcess::NormalExit && code == 0) {
          Q_EMIT eventReceived(tr("Map exported to %1/map.yaml").arg(worker->property("destination").toString()));
        } else {
          QMessageBox::warning(this, tr("Map export failed"), QString::fromUtf8(worker->readAllStandardError()));
        }
      });
    connect(worker, &QProcess::errorOccurred, this, [this, save, worker](QProcess::ProcessError error) {
      if (error == QProcess::FailedToStart) {
        save->setEnabled(true);
        QMessageBox::warning(this, tr("Map export failed"), worker->errorString());
      }
    });
  }
  connect(this, &EventPanel::eventReceived, this, [this](const QString & text) {
    events_.append(text);
    if (events_.size() > 500) {
      events_.removeFirst();
    }
    if (text.contains(filter_->text(), Qt::CaseInsensitive)) {
      history_->appendPlainText(text);
    }
  }, Qt::QueuedConnection);
  connect(filter_, &QLineEdit::textChanged, this, [this](const QString & query) {
    history_->setPlainText(events_.filter(query, Qt::CaseInsensitive).join('\n'));
    history_->verticalScrollBar()->setValue(history_->verticalScrollBar()->maximum());
  });
}


void EventPanel::initializeTypedInput(const rclcpp::Node::SharedPtr & node, const QString & base)
{
  auto * form = new QWidget(this);
  auto * rows = new QVBoxLayout(form);
  rows->setContentsMargins(0, 0, 0, 0);
  auto * label = new QLabel(tr("Robot command"), form);
  auto * edit = new QLineEdit(form);
  edit->setAccessibleName(tr("Robot command"));
  edit->setPlaceholderText(tr("Type a command for Stretch"));
  label->setBuddy(edit);
  auto * send = new QPushButton(tr("Send"), form);
  send->setEnabled(false);
  auto * command_row = new QHBoxLayout();
  command_row->addWidget(edit);
  command_row->addWidget(send);
  rows->addWidget(label);
  rows->addLayout(command_row);

  auto * prompt = new QLabel(form);
  prompt->setTextFormat(Qt::PlainText);
  prompt->setWordWrap(true);
  auto * yes = new QPushButton(tr("Yes"), form);
  auto * no = new QPushButton(tr("No"), form);
  auto * answers = new QHBoxLayout();
  answers->addWidget(yes);
  answers->addWidget(no);
  rows->addWidget(prompt);
  rows->addLayout(answers);
  layout()->addWidget(form);
  form->setEnabled(false);
  prompt->hide();
  yes->hide();
  no->hide();

  auto qos = rclcpp::QoS(1).reliable();
  input_publisher_ = node->create_publisher<std_msgs::msg::String>(
    (base + "/submit").toStdString(), qos);
  auto submit = [this, form](const QString & text) {
    if (!form->isEnabled() || active_token_.isEmpty() || text.trimmed().isEmpty()) {
      return;
    }
    if (input_publisher_->get_subscription_count() == 0) {
      Q_EMIT eventReceived(tr("Connecting to PLINY. Please submit again in a moment."));
      return;
    }
    std_msgs::msg::String message;
    QJsonObject submission{{"token", active_token_}, {"text", text}};
    message.data = QJsonDocument(submission).toJson(QJsonDocument::Compact).toStdString();
    submitted_token_ = active_token_;
    form->setEnabled(false);
    input_publisher_->publish(message);
  };
  connect(edit, &QLineEdit::textChanged, send, [send](const QString & text) {
    send->setEnabled(!text.trimmed().isEmpty());
  });
  connect(edit, &QLineEdit::returnPressed, send, &QPushButton::click);
  connect(send, &QPushButton::clicked, this, [edit, submit]() { submit(edit->text().trimmed()); });
  connect(yes, &QPushButton::clicked, this, [submit]() { submit("yes"); });
  connect(no, &QPushButton::clicked, this, [submit]() { submit("no"); });

  connect(this, &EventPanel::inputStateReceived, this,
    [this, form, label, edit, send, prompt, yes, no](const QString & phase,
      const QString & token, const QString & command) {
      const bool composing = phase == "command";
      const bool confirming = phase == "confirm";
      if (composing && token != active_token_) {
        edit->clear();
      }
      active_token_ = token;
      label->setVisible(!confirming);
      edit->setVisible(!confirming);
      send->setVisible(!confirming);
      prompt->setVisible(confirming);
      yes->setVisible(confirming);
      no->setVisible(confirming);
      if (confirming) {
        prompt->setText(tr("Confirm this command?\n%1").arg(command));
      }
      form->setEnabled((composing || confirming) && !token.isEmpty() && token != submitted_token_);
    }, Qt::QueuedConnection);
  input_subscription_ = node->create_subscription<std_msgs::msg::String>(
    (base + "/state").toStdString(), qos.transient_local(),
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      const auto state = QJsonDocument::fromJson(QByteArray::fromStdString(message->data)).object();
      Q_EMIT inputStateReceived(state["phase"].toString(), state["token"].toString(),
        state["command"].toString());
    });
}

void EventPanel::onInitialize()
{
  const auto abstraction = getDisplayContext()->getRosNodeAbstraction().lock();
  if (!abstraction) {
    history_->setPlaceholderText(tr("RViz ROS node unavailable"));
    return;
  }
  auto node = abstraction->get_raw_node();
  const auto input_base = qEnvironmentVariable("PLINY_RVIZ_INPUT");
  if (!input_base.isEmpty()) {
    initializeTypedInput(node, input_base);
  }
  auto qos = rclcpp::QoS(rclcpp::KeepLast(100)).reliable().transient_local();
  subscription_ = node->create_subscription<std_msgs::msg::String>(
    "/pliny/events", qos, [this](std_msgs::msg::String::ConstSharedPtr msg) {
      Q_EMIT eventReceived(QString::fromStdString(msg->data));
    });
}
}  // namespace pliny

PLUGINLIB_EXPORT_CLASS(pliny::EventPanel, rviz_common::Panel)
