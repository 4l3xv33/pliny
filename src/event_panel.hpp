#pragma once

#include <QStringList>
#include <rviz_common/panel.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/publisher.hpp>
#include <rclcpp/subscription.hpp>
#include <std_msgs/msg/string.hpp>

class QLineEdit;
class QPlainTextEdit;

namespace pliny
{
class EventPanel : public rviz_common::Panel
{
  Q_OBJECT
public:
  explicit EventPanel(QWidget * parent = nullptr);
  void onInitialize() override;

Q_SIGNALS:
  void eventReceived(QString text);
  void inputStateReceived(QString phase, QString token, QString command);

private:
  void initializeTypedInput(const rclcpp::Node::SharedPtr & node, const QString & base);
  QString active_token_;
  QString submitted_token_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr input_publisher_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr input_subscription_;
  QLineEdit * filter_;
  QPlainTextEdit * history_;
  QStringList events_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr subscription_;
};
}  // namespace pliny
